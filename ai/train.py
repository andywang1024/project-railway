"""Trains the policy/value network on self-play records and writes the weights file.

Usage: python train.py --data DIR [DIR ...] --out weights.json [--init weights.json]
       [--epochs 2] [--hidden 256] [--blocks 3] [--batch 1024] [--lr 1e-3] [--seed 0]
       [--metrics metrics.json]

Losses: policy cross-entropy against the search's visit shares over the legal steps (a
step's logit is the sum of its token logits), value cross-entropy against the final win
shares, and a small auxiliary regression on the final VP margins. The validation set is
split by game (about 5% of games), so positions of one game never sit on both sides.
Value-only samples (nLegal 0, fast-search positions recorded with selfplay --fast-record)
are skipped unless --value-only: then every step adds some of them to the value and
auxiliary losses, in proportion to their number (each sample is seen about as often as a
policy sample; the policy batch is unchanged).
"""

import argparse
import gc
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import net as netlib
import records


Q_WEIGHT = 0.5


def to_device(r, device, obs_limit=2.5e9, pin=True):
    t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt))).to(device)
    # many observations (value-only samples) stay in pinned host memory; each batch's rows
    # are copied over (obs_rows). pin=False (--no-pin): ordinary host memory, for data sets
    # too large to pin (about 9 GB of observations failed on 32 GB RAM and broke CUDA after)
    obs = torch.from_numpy(np.ascontiguousarray(r.obs))
    if device == "cuda" and r.obs.nbytes > obs_limit:
        if pin:
            obs = obs.pin_memory()
    else:
        obs = obs.to(device)
    return {
        "obs": obs,
        "value": t(r.value),
        "aux": t(r.aux),
        "q": t(r.q),
        "n_legal": t(r.n_legal),
        "start": t(r.start),
        "tokens": t(r.tokens),
        "policy": t(r.policy),
    }


def value_losses(d, idx, vlog, aux):
    # value target: the final shares, mixed with the search's root estimate where there is
    # one (all positions of a game share one outcome, which the network can memorise; the
    # search estimate differs per position and is less noisy)
    q = d["q"][idx]
    has_q = ~torch.isnan(q[:, 0])
    vt = torch.where(has_q[:, None], (1 - Q_WEIGHT) * d["value"][idx] + Q_WEIGHT * torch.nan_to_num(q), d["value"][idx])
    lv = -(vt * F.log_softmax(vlog, 1)).sum(1)
    la = ((aux - d["aux"][idx]) ** 2).mean(1)
    return lv, la


def obs_rows(d, idx):
    obs = d["obs"]
    if obs.device == idx.device:
        return obs[idx].float()
    return obs[idx.cpu()].to(idx.device, non_blocking=True).float()


def batch_losses(model, d, idx, vidx=None):
    """Losses on the policy samples idx; with vidx (value-only samples) the value and
    auxiliary losses average over both."""
    x = obs_rows(d, idx if vidx is None else torch.cat([idx, vidx]))
    plog, vlog, aux = model(x)
    if vidx is not None:
        lv2, la2 = value_losses(d, vidx, vlog[len(idx) :], aux[len(idx) :])
        plog, vlog, aux = plog[: len(idx)], vlog[: len(idx)], aux[: len(idx)]
    L = d["n_legal"][idx]
    lmax = int(L.max())
    ar = torch.arange(lmax, device=x.device)
    mask = ar[None, :] < L[:, None]
    pos = torch.where(mask, d["start"][idx, None] + ar[None, :], torch.zeros_like(mask, dtype=torch.long))
    tok = d["tokens"][pos].long()  # [B, lmax, maxTokens]
    padded = torch.cat([plog, torch.zeros_like(plog[:, :1])], 1)
    step_logit = padded.gather(1, tok.flatten(1)).view(tok.shape).sum(-1)
    step_logit = step_logit.masked_fill(~mask, -1e9)
    logp = F.log_softmax(step_logit, 1)
    target = torch.where(mask, d["policy"][pos], torch.zeros((), device=x.device))
    lp = -(target * logp).sum(1)
    ent = -(target * torch.log(target.clamp_min(1e-12))).sum(1)
    top1 = (step_logit.argmax(1) == target.argmax(1)).float()
    lv, la = value_losses(d, idx, vlog, aux)
    if vidx is not None:
        lv, la = torch.cat([lv, lv2]), torch.cat([la, la2])
    return lp.mean(), lv.mean(), la.mean(), (lp - ent).mean(), top1.mean()


def evaluate_value(model, d, idx, batch):
    """Value cross-entropy against the final shares alone (no search estimate), and aux."""
    model.eval()
    ce, la = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            part = idx[i : i + batch]
            _, vlog, aux = model(obs_rows(d, part))
            ce += float(-(d["value"][part] * F.log_softmax(vlog, 1)).sum())
            la += float(((aux - d["aux"][part]) ** 2).mean(1).sum())
    model.train()
    n = max(1, len(idx))
    return {"valueOutcome": ce / n, "aux": la / n}


def evaluate(model, d, idx, batch):
    model.eval()
    sums = np.zeros(5)
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            part = idx[i : i + batch]
            sums += np.array([float(v) for v in batch_losses(model, d, part)]) * len(part)
    model.train()
    p, v, a, kl, top1 = sums / max(1, len(idx))
    return {"policy": p, "value": v, "aux": a, "policyKL": kl, "top1": top1}


def prepare(dirs, args, device):
    """Loads records, splits them by game into training / validation, moves them to the device."""
    r = records.load(dirs)
    games = r.game.astype(np.int64)
    val_game = ((games * 2654435761) % 2**32) / 2**32 < args.holdout
    has_policy = r.n_legal > 0
    s = {"games": games, "has_policy": has_policy}
    for k, sel in (("val_idx", val_game & has_policy), ("train_idx", ~val_game & has_policy),
                   ("vval_idx", val_game & ~has_policy), ("vtrain_idx", ~val_game & ~has_policy)):
        s[k] = torch.from_numpy(np.nonzero(sel)[0]).to(device)
    s["use_v"] = args.value_only and len(s["vtrain_idx"]) > 0
    s["value_batch"] = round(args.batch * len(s["vtrain_idx"]) / max(1, len(s["train_idx"]))) if s["use_v"] else 0
    s["d"] = to_device(r, device, pin=not args.no_pin)
    vb = s["value_batch"]
    used = f", {vb} per step" if s["use_v"] else ", not used"
    print(f"{int(has_policy.sum())} samples ({len(s['train_idx'])} train / {len(s['val_idx'])} validation) + {int((~has_policy).sum())} value-only "
          f"({len(s['vtrain_idx'])} / {len(s['vval_idx'])}{used}) from {len(np.unique(games))} games, device {device}", flush=True)
    return r, s


def train_step(model, opt, s, args, device):
    idx = s["train_idx"][torch.randint(len(s["train_idx"]), (args.batch,), device=device)]
    vidx = s["vtrain_idx"][torch.randint(len(s["vtrain_idx"]), (s["value_batch"],), device=device)] if s["use_v"] else None
    lp, lv, la, _, _ = batch_losses(model, s["d"], idx, vidx)
    loss = lp + args.value_weight * lv + args.aux_weight * la
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    return lp, lv


def train_sharded(model, args, device):
    """--shard-iters N (2026-11-20, for data sets larger than memory, e.g. 350 iterations when 24
    fit): every epoch shuffles the data directories into shards of about N, loads one shard at a
    time and trains on it (that shard's training samples x the epoch fraction / batch steps), then
    frees it. One learning-rate schedule over the whole run: 5% linear warm-up from lr/25, then
    cosine down to lr/1000 (the shape of OneCycle); the total is estimated from the first shard.
    No early stopping: the final weights are kept. Returns the last shard's validation metrics."""
    rng = np.random.default_rng(args.seed)
    dirs = list(args.data)
    n_shards = math.ceil(len(dirs) / args.shard_iters)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total, step, epoch, m, s = None, 0, 0, None, None
    t0 = time.time()
    while epoch < args.epochs:
        frac = min(1.0, args.epochs - epoch)
        order = rng.permutation(len(dirs))
        for k in range(n_shards):
            part = [dirs[i] for i in order[k::n_shards]]
            s = None
            _, s = prepare(part, args, device)
            shard_steps = max(1, int(frac * len(s["train_idx"]) / args.batch))
            if total is None:
                total = int(len(s["train_idx"]) / args.batch * len(dirs) / len(part) * args.epochs)
            for _ in range(shard_steps):
                p = min(1.0, step / max(1, total))
                lr = args.lr * (1 / 25 + (1 - 1 / 25) * p / 0.05) if p < 0.05 else \
                    args.lr * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * (p - 0.05) / 0.95)))
                for g in opt.param_groups:
                    g["lr"] = lr
                lp, lv = train_step(model, opt, s, args, device)
                step += 1
            m = evaluate(model, s["d"], s["val_idx"], 4096)
            print(f"step {step}/{total}: epoch {epoch + 1} shard {k + 1}/{n_shards} lr {lr:.2e} train policy {lp.item():.4f} value {lv.item():.4f} | "
                  f"validation " + " ".join(f"{a} {b:.4f}" for a, b in m.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
            if k + 1 < n_shards or epoch + frac < args.epochs:
                s = None
                gc.collect()
                torch.cuda.empty_cache()
        epoch += 1
    m_v = evaluate_value(model, s["d"], torch.cat([s["val_idx"], s["vval_idx"]]), 4096)
    return {**m, **m_v}, step, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=3e-4, help="learning rate when starting from --init")
    ap.add_argument("--q-weight", type=float, default=0.5)
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--value-weight", type=float, default=0.3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--evals", type=int, default=10, help="validation checks; the best one is kept")
    ap.add_argument("--max-regress", type=float,
                    help="keep the final weights unless their validation score is worse than the start by more than this")
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--value-only", action="store_true", help="train the value and auxiliary heads on the value-only samples too")
    ap.add_argument("--arch", choices=["mlp", "entity"], default="mlp",
                    help="mlp: the residual MLP (net.py); entity: the entity Transformer (entity_net.py, --d-model/--layers/--heads)")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--entity-tokens", choices=["full", "compact"], default="full",
                    help="entity tokens: full (157: every space, merchant slot and card class its own token) or compact "
                         "(72: spaces and merchant slots inside their location's token, cards inside the global token)")
    ap.add_argument("--entity-policy", choices=["pooled", "entity"], default="pooled",
                    help="entity policy head: pooled (one vector -> all 228 logits) or entity (pooled plus a score from the "
                         "location / link token of each build target, sell space, merchant slot and link; needs compact tokens)")
    ap.add_argument("--shard-iters", type=int, default=0,
                    help="train in shards of about this many data directories, loading one shard at a time (data larger than memory)")
    ap.add_argument("--no-pin", action="store_true", help="keep large observation sets in ordinary (not pinned) host memory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--metrics")
    args = ap.parse_args()

    global Q_WEIGHT
    Q_WEIGHT = args.q_weight
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.shard_iters:
        h = records.load(args.data[:1]).header
    else:
        r, s = prepare(args.data, args, device)
        h = r.header
        d, games, has_policy = s["d"], s["games"], s["has_policy"]
        val_idx, train_idx, vval_idx, vtrain_idx = s["val_idx"], s["train_idx"], s["vval_idx"], s["vtrain_idx"]
        use_v, value_batch = s["use_v"], s["value_batch"]

    if args.arch == "entity":
        import entity_net

        model = entity_net.EntityNet(h["obsSize"], h["policySize"], args.d_model, args.layers, args.heads, args.hidden, args.entity_tokens, args.entity_policy).to(device)
        print(f"entity Transformer {model.config}, {sum(p.numel() for p in model.parameters())} parameters")
    else:
        model = netlib.Net(h["obsSize"], h["policySize"], args.hidden, args.blocks).to(device)
    if args.init and args.arch == "entity":
        init, payload = netlib.load(args.init, device)
        if {"tokens": "full", "policy": "pooled", **payload.get("config", {})} == model.config:
            model.load_state_dict(init.state_dict())
        else:
            print("init weights have a different architecture, starting fresh")
    elif args.init:
        init, payload = netlib.load(args.init, device)
        if (payload["hidden"], payload["blocks"]) == (args.hidden, args.blocks):
            model.load_state_dict(init.state_dict())
        else:
            print("init weights have a different architecture, starting fresh")
    save = (lambda meta: entity_net.save(model, args.out, h["obsHash"], h["actionVersion"], meta)) if args.arch == "entity" else \
        (lambda meta: netlib.save(model, args.out, h["obsHash"], h["actionVersion"], meta))
    if args.shard_iters:
        after, steps, secs = train_sharded(model, args, device)
        print("after ", json.dumps({k: round(v, 4) for k, v in after.items()}), f"({secs:.0f}s)")
        meta = {"data": [str(x) for x in args.data], "shardIters": args.shard_iters, "epochs": args.epochs, "steps": steps,
                "init": args.init, "validation": after}
        save(meta)
        if args.metrics:
            with open(args.metrics, "w", encoding="utf-8") as f:
                json.dump({"after": after, "seconds": secs, **meta}, f, indent=1)
        return
    lr = args.finetune_lr if args.init else args.lr
    steps = max(1, int(args.epochs * len(train_idx) / args.batch))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    # early stopping: each game's positions share one outcome, so the value head can
    # memorise games; keep the checkpoint with the best validation loss
    score = lambda m: m["policy"] + args.value_weight * m["value"] + args.aux_weight * m["aux"]
    # value on all held-out positions (policy and value-only) against the outcome alone: the
    # measure of the value head that does not depend on the search's estimate
    all_val = torch.cat([val_idx, vval_idx])
    before = evaluate(model, d, val_idx, 4096)
    before_v = evaluate_value(model, d, all_val, 4096)
    print("before", json.dumps({k: round(v, 4) for k, v in {**before, **before_v}.items()}))
    best, best_state, best_step = score(before), {k: v.clone() for k, v in model.state_dict().items()}, 0
    t0 = time.time()
    for step in range(steps):
        lp, lv = train_step(model, opt, s, args, device)
        sched.step()
        if (step + 1) % max(1, steps // args.evals) == 0 or step + 1 == steps:
            m = evaluate(model, d, val_idx, 4096)
            print(f"step {step + 1}/{steps}: train policy {lp.item():.4f} value {lv.item():.4f} | validation "
                  + " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
            if score(m) < best:
                best, best_state, best_step = score(m), {k: v.clone() for k, v in model.state_dict().items()}, step + 1
    # in the loop only the newest data set in the window is new to the network, so the
    # validation loss over the whole window moves by about 1e-3 either way and "best" can
    # throw an iteration's training away on noise
    last_ok = args.max_regress is not None and score(m) <= score(before) + args.max_regress
    if last_ok:
        best_step = steps
    else:
        model.load_state_dict(best_state)
    print(f"keeping step {best_step}")
    after = evaluate(model, d, val_idx, 4096)
    after_v = evaluate_value(model, d, all_val, 4096)
    secs = time.time() - t0
    print("after ", json.dumps({k: round(v, 4) for k, v in {**after, **after_v}.items()}), f"({secs:.0f}s)")
    meta = {
        "samples": int(has_policy.sum()),
        "valueOnlySamples": int((~has_policy).sum()),
        "valueBatch": value_batch,
        "games": int(len(np.unique(games))),
        "data": [str(x) for x in args.data],
        "epochs": args.epochs,
        "steps": steps,
        "keptStep": best_step,
        "init": args.init,
        "validation": after,
        "validationValue": after_v,
    }
    save(meta)
    if args.metrics:
        with open(args.metrics, "w", encoding="utf-8") as f:
            json.dump({"before": before, "after": after, "beforeValue": before_v, "afterValue": after_v, "seconds": secs, **meta}, f, indent=1)


if __name__ == "__main__":
    main()
