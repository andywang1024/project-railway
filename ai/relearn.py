"""Search-to-learning test on tools/relabel.ts output: can the network learn what a deeper
search adds? From the same weights, one student per label set (same positions, same
updates, same value target: the game outcome) is trained; all students and the start are
then measured on held-out games (split by game) against every label set's targets, as KL
(target entropies differ between teachers, so raw CE would mislead) and top-1 agreement.
The teacher's own run-to-run noise comes from the repeat sets (r200a/b, r800a/b).
Writes <out>/relearn.json and one weights file per student (<out>/student-<set>.json).
Usage: python relearn.py --data DIR --init weights.json [--sets a200n,c200,b800] [--steps 300]
       [--batch 512] [--lr 3e-4] [--holdout 0.2] [--evals 10]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import net as netlib
import records
import train


def tv_kl(a, b):
    """Mean total variation and KL(a || b) between two aligned label sets' policy targets."""
    tv, kl = [], []
    for i in range(len(a.n_legal)):
        s, n = a.start[i], a.n_legal[i]
        p, q = a.policy[s : s + n].astype(np.float64), b.policy[s : s + n].astype(np.float64)
        tv.append(0.5 * np.abs(p - q).sum())
        m = p > 0
        kl.append(float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-6)))).sum()))
    se = lambda x: float(np.std(x) / np.sqrt(len(x)))
    return {"tv": float(np.mean(tv)), "tvSe": se(tv), "kl": float(np.mean(kl)), "klSe": se(kl), "n": len(tv)}


def measure(model, d, idx, batch=4096):
    """KL to the set's targets, policy CE and top-1 agreement with its most visited step on idx."""
    model.eval()
    kl = ce = top1 = 0.0
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            part = idx[i : i + batch]
            lp, _, _, k, t = train.batch_losses(model, d, part)
            kl, ce, top1 = kl + float(k) * len(part), ce + float(lp) * len(part), top1 + float(t) * len(part)
    model.train()
    return {"kl": kl / len(idx), "ce": ce / len(idx), "top1": top1 / len(idx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--sets", default="a200n,c200,b800")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-weight", type=float, default=0.3)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--evals", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    # the value target is the outcome alone, so the students differ only in their policy targets
    train.Q_WEIGHT = 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.data)
    sets = args.sets.split(",")
    R = {n: records.load([str(root / n)]) for n in sets}
    base = R[sets[0]]
    for n in sets[1:]:
        for k in ("obs", "n_legal", "tokens", "game"):
            if not np.array_equal(getattr(base, k), getattr(R[n], k)):
                raise SystemExit(f"{n} is not aligned with {sets[0]} ({k})")
    games = base.game.astype(np.int64)
    val_game = ((games * 2654435761) % 2**32) / 2**32 < args.holdout
    train_idx = torch.from_numpy(np.nonzero(~val_game)[0]).to(dev)
    val_idx = torch.from_numpy(np.nonzero(val_game)[0]).to(dev)
    D = {n: train.to_device(R[n], dev) for n in sets}
    out = {"data": str(root), "init": args.init, "args": vars(args), "positions": len(games),
           "train": len(train_idx), "validation": len(val_idx), "games": int(len(np.unique(games))),
           "validationGames": int(len(np.unique(games[val_game])))}
    print(f"{len(games)} positions from {out['games']} games: {len(train_idx)} train / {len(val_idx)} validation")

    # teacher agreement: on the validation positions, and the repeat sets for the run-to-run noise
    vmask = val_game
    sub = lambda r: type("S", (), {"n_legal": r.n_legal[vmask], "start": r.start[vmask], "policy": r.policy})
    teach = {}
    for i, a in enumerate(sets):
        for b in sets[i + 1 :]:
            teach[f"{a}|{b}"] = tv_kl(sub(R[b]), sub(R[a]))
    for a, b in (("r200a", "r200b"), ("r800a", "r800b")):
        if (root / a).exists():
            teach[f"{a}|{b}"] = tv_kl(records.load([str(root / b)]), records.load([str(root / a)]))
    out["teachers"] = teach
    for k, v in teach.items():
        print(f"teacher {k}: TV {v['tv']:.3f} ± {v['tvSe']:.3f}, KL {v['kl']:.3f} ± {v['klSe']:.3f} (n {v['n']})")

    start, payload = netlib.load(args.init, dev)
    out["start"] = {n: measure(start, D[n], val_idx) for n in sets}
    print("start", json.dumps({n: {k: round(v, 4) for k, v in m.items()} for n, m in out["start"].items()}))
    out["students"] = {}
    for n in sets:
        torch.manual_seed(args.seed)
        model, _ = netlib.load(args.init, dev)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
        g = torch.Generator(device=dev).manual_seed(args.seed)
        curve = []
        t0 = time.time()
        for step in range(args.steps):
            # the same batches for every student
            idx = train_idx[torch.randint(len(train_idx), (args.batch,), device=dev, generator=g)]
            lp, lv, _, _, _ = train.batch_losses(model, D[n], idx)
            loss = lp + args.value_weight * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % max(1, args.steps // args.evals) == 0 or step + 1 == args.steps:
                curve.append({"step": step + 1, **{f"kl_{m}": measure(model, D[m], val_idx)["kl"] for m in sets}})
        final = {m: measure(model, D[m], val_idx) for m in sets}
        out["students"][n] = {"final": final, "curve": curve, "seconds": round(time.time() - t0, 1)}
        w = root / f"student-{n}.json"
        netlib.save(model, str(w), payload["obsHash"], payload["actionVersion"], {**payload.get("meta", {}), "relearn": n})
        print(f"student {n}:", json.dumps({m: {k: round(v, 4) for k, v in x.items()} for m, x in final.items()}))
    (root / "relearn.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
