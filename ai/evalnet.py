"""Offline comparison of networks on held-out self-play records (games none of them trained on).

Per network: value cross-entropy against the final win shares (all positions, including
value-only ones), the same over the last quarter of each game, the share of last-quarter
positions where the predicted winner wins, and policy cross-entropy / top-1 on the
positions with a search target. A base-layout network reads the base part of
extended-layout records; the confidence intervals of a difference against the first
network are paired by game (positions of one game are not independent).
Usage: python evalnet.py --data DIR [DIR ...] --w a.json b.json ...
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

import net as netlib
import records


def per_position(model, r, device):
    n = len(r)
    size = model.obs_size
    vce = np.zeros(n)
    win = np.zeros(n)
    pce = np.full(n, np.nan)
    top1 = np.full(n, np.nan)
    model.eval()
    with torch.no_grad():
        for i in range(0, n, 4096):
            x = torch.from_numpy(r.obs[i : i + 4096, :size].astype(np.float32)).to(device)
            plog, vlog, _ = model(x)
            v = torch.from_numpy(r.value[i : i + 4096]).to(device)
            vce[i : i + 4096] = (-(v * F.log_softmax(vlog, 1)).sum(1)).cpu().numpy()
            win[i : i + 4096] = v.gather(1, vlog.argmax(1, keepdim=True)).squeeze(1).cpu().numpy()
            # the padding token reads 0
            plog = plog.cpu().numpy()
            plog = np.concatenate([plog, np.zeros((len(x), 1))], 1)
            for j in range(len(x)):
                k = i + j
                L = r.n_legal[k]
                if L == 0:
                    continue
                s = r.start[k]
                logit = plog[j][r.tokens[s : s + L].astype(np.int64)].sum(1)
                logp = logit - logit.max()
                logp -= np.log(np.exp(logp).sum())
                t = r.policy[s : s + L]
                pce[k] = -(t * logp).sum()
                top1[k] = float(logit.argmax() == t.argmax())
    return vce, win, pce, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--w", nargs="+", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = records.load(args.data)
    n = len(r)
    games, gi = np.unique(r.game, return_inverse=True)
    # progress through the game: rank of the position among its game's positions
    rank = np.zeros(n)
    for g in range(len(games)):
        idx = np.nonzero(gi == g)[0]
        rank[idx] = np.arange(len(idx)) / len(idx)
    late = rank >= 0.75
    print(f"{n} positions ({int((r.n_legal > 0).sum())} with a policy target) from {len(games)} games")

    def by_game(x, mask):
        m = mask & ~np.isnan(x)
        s = np.bincount(gi[m], weights=x[m], minlength=len(games))
        c = np.bincount(gi[m], minlength=len(games))
        return s, c

    def ratio_ci(x, mask, base=None):
        # mean over positions with a by-game (cluster) 95% interval; paired if base is given
        s, c = by_game(x if base is None else x - base, mask)
        keep = c > 0
        mean = s[keep].sum() / c[keep].sum()
        resid = s[keep] - mean * c[keep]
        se = np.sqrt((resid**2).sum()) / c[keep].sum()
        return mean, 1.96 * se

    results, first = [], None
    for w in args.w:
        model, _ = netlib.load(w, device)
        if model.obs_size > r.obs.shape[1]:
            raise SystemExit(f"{w} needs the extended observation; these records have the base layout")
        cur = per_position(model, r, device)
        names = ("valueCE", "valueCE_late", "winnerAcc_late", "policyCE", "top1")
        series = (cur[0], cur[0], cur[1], cur[2], cur[3])
        masks = (np.ones(n, bool), late, late, r.n_legal > 0, r.n_legal > 0)
        row = {"w": w}
        for name, x, m, k in zip(names, series, masks, range(5)):
            mean, ci = ratio_ci(x, m)
            row[name] = round(float(mean), 4)
            if first is not None:
                base = (first[0], first[0], first[1], first[2], first[3])[k]
                d, dci = ratio_ci(x, m, base)
                row[f"d_{name}"] = f"{d:+.4f} +- {dci:.4f}"
        if first is None:
            first = cur
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
