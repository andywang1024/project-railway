"""Value-head and policy diagnostics of a network on held-out self-play records.
python -I calib.py <ai dir> <weights.json> <data dir> [<data dir> ...]"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import torch.nn.functional as F

import net as netlib
import records

dev = "cuda" if torch.cuda.is_available() else "cpu"
model, _ = netlib.load(sys.argv[2], dev)
model.eval()
r = records.load(sys.argv[3:])
n = len(r)

# progress through each game: rank of the sample among its game's samples
order = np.lexsort((np.arange(n), r.game))
rank = np.empty(n)
g_sorted = r.game[order]
first = np.r_[True, g_sorted[1:] != g_sorted[:-1]]
idx_first = np.maximum.accumulate(np.where(first, np.arange(n), 0))
counts = np.bincount(np.cumsum(first) - 1)
rank[order] = (np.arange(n) - idx_first) / counts[np.cumsum(first) - 1]

vlogp = np.zeros((n, 4), np.float32)
top1 = np.zeros(n, bool)
with torch.no_grad():
    for i in range(0, n, 4096):
        x = torch.from_numpy(r.obs[i : i + 4096].astype(np.float32)).to(dev)
        plog, vlog, _ = model(x)
        vlogp[i : i + 4096] = F.log_softmax(vlog, 1).cpu().numpy()
        plog = plog.cpu().numpy()
        for j in range(len(x)):
            k = i + j
            s, L = r.start[k], r.n_legal[k]
            tok = r.tokens[s : s + L].astype(np.int64)
            pad = np.r_[plog[j], 0.0]
            logits = pad[tok].sum(1)
            top1[k] = logits.argmax() == r.policy[s : s + L].argmax()

z = r.value  # final win shares, seat 0 = player to move
ce = -(z * vlogp).sum(1)
mean_z = z.mean(0)
ce_base = -(z * np.log(mean_z)).sum(1)
p = np.exp(vlogp)
print(f"{n} samples, {len(np.unique(r.game))} games; mean outcome by seat (mover first) {np.round(mean_z, 3)}")
print(f"value CE vs final outcome: net {ce.mean():.3f} | seat-frequency baseline {ce_base.mean():.3f} | uniform {np.log(4):.3f}")
print(f"winner picked (argmax = a winner): {(z[np.arange(n), p.argmax(1)] > 0).mean():.3f}  (baseline {(z[:, mean_z.argmax()] > 0).mean():.3f})")
for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]:
    m = (rank >= lo) & (rank < hi)
    print(f"  game {lo:.0%}-{min(hi, 1):.0%}: CE net {ce[m].mean():.3f} base {ce_base[m].mean():.3f} | winner picked {(z[m][np.arange(m.sum()), p[m].argmax(1)] > 0).mean():.3f}")
print("calibration of P(mover wins): bin -> mean predicted / actual / count")
pm = p[:, 0]
for lo in np.arange(0, 1, 0.1):
    m = (pm >= lo) & (pm < lo + 0.1)
    if m.sum() > 50:
        print(f"  {lo:.1f}-{lo + 0.1:.1f}: {pm[m].mean():.3f} / {z[m, 0].mean():.3f} / {m.sum()}")
multi = r.n_legal > 1
print(f"policy top-1 (whole step = search's most visited): all {top1.mean():.3f}, positions with >1 legal step {top1[multi].mean():.3f} ({multi.mean():.0%} of samples); mean legal steps {r.n_legal.mean():.1f}, median {np.median(r.n_legal):.0f}")
