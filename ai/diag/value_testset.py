"""Scores networks' value heads on a fixed value test set (valuediag output with "obs").
python -I value_testset.py <ai dir> <testset.jsonl> <weights.json> [<weights.json> ...]

Truth per position: qhat = mean mover's share of 32 continuations (see value_headroom.py). For each
network: excess RMSE / R^2 / bias of its value against qhat, the margin head likewise, and by stage.
With several networks, the paired difference in squared error against the first one (the noise
term cancels, so this is far more sensitive than either number alone). 95% bootstrap intervals."""
import json
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import torch.nn.functional as F

import net as netlib

rows = [json.loads(x) for x in open(sys.argv[2], encoding="utf8") if x.strip()]
if "obs" not in rows[0]:
    raise SystemExit(f"{sys.argv[2]}: no observations (made by an older valuediag)")
n = len(rows)
me = np.array([r["me"] for r in rows])
obs = np.stack([np.frombuffer(bytes.fromhex(r["obs"]), "<f2") for r in rows]).astype(np.float32)
cont = [np.array([c[r["me"]] for c in r["cont"]]) for r in rows]
K = np.array([len(c) for c in cont])
qhat = np.array([c.mean() for c in cont])
noise = np.array([c.var(ddof=1) for c in cont]) / K
cm = [np.array([v[r["me"]] - np.mean(v) for v in r["contVp"]]) for r in rows]
mhat = np.array([m.mean() for m in cm])
mnoise = np.array([m.var(ddof=1) for m in cm]) / K
era = np.array([r["era"] for r in rows])
rnd = np.array([r["round"] for r in rows])
online = np.array([r["net"][r["me"]] for r in rows])
stages = [("canal r1-4", (era == 0) & (rnd <= 4)), ("canal r5+", (era == 0) & (rnd > 4)),
          ("rail r1-4", (era == 1) & (rnd <= 4)), ("rail r5+", (era == 1) & (rnd > 4))]
rng = np.random.default_rng(0)
B = rng.integers(0, n, size=(1000, n))
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{n} positions x {K.min()} continuations, observation {rows[0]['obsHash']} ({obs.shape[1]} inputs)")


def predict(path):
    model, meta = netlib.load(path, dev)
    model.eval()
    if model.obs_size != obs.shape[1]:
        raise SystemExit(f"{path}: {model.obs_size} inputs, the test set has {obs.shape[1]}")
    v, a = [], []
    with torch.no_grad():
        for i in range(0, n, 2048):
            pol, vlog, aux = model(torch.from_numpy(obs[i : i + 2048]).to(dev))
            v.append(F.softmax(vlog, 1)[:, 0].cpu().numpy())
            a.append(aux[:, 0].cpu().numpy() * 20)
    return np.concatenate(v), np.concatenate(a)


def summary(pred, truth, nz, ix=None):
    ix = np.arange(n) if ix is None else ix
    def one(j):
        e = np.mean((pred[j] - truth[j]) ** 2) - np.mean(nz[j])
        return e, 1 - e / (np.var(truth[j]) - np.mean(nz[j])), np.mean(pred[j] - truth[j])
    bs = np.array([one(ix[b % len(ix)]) for b in rng.integers(0, len(ix), size=(1000, len(ix)))])
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    e, r2, bias = one(ix)
    rm = lambda x: np.sqrt(max(x, 0))
    return f"excess RMSE {rm(e):.4f} [{rm(lo[0]):.4f}, {rm(hi[0]):.4f}], R^2 {r2:.3f} [{lo[1]:.3f}, {hi[1]:.3f}], bias {bias:+.4f}"


first = None
for k, path in enumerate(sys.argv[3:]):
    p, a = predict(path)
    print(f"\n{path}")
    if k == 0:
        print(f"  offline vs recorded online value (first network should be the generating one): max |diff| {np.abs(p - online).max():.4f}")
    print(f"  value : {summary(p, qhat, noise)}")
    print(f"  margin: {summary(a, mhat, mnoise)}")
    for name, m in stages:
        ix = np.where(m)[0]
        print(f"  {name} ({len(ix)}): {summary(p, qhat, noise, ix)}")
    if first is None:
        first = p
    else:
        d = (p - qhat) ** 2 - (first - qhat) ** 2
        v = d[B].mean(1)
        print(f"  vs first network: MSE {d.mean():+.5f} [{np.percentile(v, 2.5):+.5f}, {np.percentile(v, 97.5):+.5f}] (negative = better)")
