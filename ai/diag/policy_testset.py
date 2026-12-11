"""Scores networks' policy heads on held-out self-play records (2026-11-20, entity policy head).
python -I policy_testset.py <ai dir> <data dir>[;<data dir>...] <weights.json> [<weights.json> ...]

For every recorded search position (value-only samples skipped): cross-entropy of the network's
policy against the search's visit shares, the same minus the target's entropy (KL), and whether the
network's top step is the search's top step. With several networks, the paired difference against
the first one; 95% intervals by a bootstrap over games (positions of one game move together)."""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import torch
import torch.nn.functional as F

import net as netlib
import records

r = records.load(sys.argv[2].split(";"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
pol = np.nonzero(r.n_legal > 0)[0]
games = r.game.astype(np.int64)[pol]
ug, gi = np.unique(games, return_inverse=True)
G = len(ug)
print(f"{len(pol)} positions from {G} games in {sys.argv[2]}")
n_legal = torch.from_numpy(r.n_legal.astype(np.int64)).to(dev)
start = torch.from_numpy(r.start.astype(np.int64)).to(dev)
tokens = torch.from_numpy(r.tokens.astype(np.int64)).to(dev)
policy = torch.from_numpy(r.policy.astype(np.float32)).to(dev)


def score(path):
    m, _ = netlib.load(path, dev)
    m.eval()
    ce, kl, top = [], [], []
    with torch.no_grad():
        for i in range(0, len(pol), 2048):
            idx = torch.from_numpy(pol[i : i + 2048]).to(dev)
            plog, _, _ = m(torch.from_numpy(r.obs[pol[i : i + 2048]].astype(np.float32)).to(dev))
            L = n_legal[idx]
            ar = torch.arange(int(L.max()), device=dev)
            mask = ar[None, :] < L[:, None]
            pos = torch.where(mask, start[idx, None] + ar[None, :], torch.zeros_like(mask, dtype=torch.long))
            tok = tokens[pos]
            padded = torch.cat([plog.float(), torch.zeros_like(plog[:, :1]).float()], 1)
            step = padded.gather(1, tok.flatten(1)).view(tok.shape).sum(-1).masked_fill(~mask, -1e9)
            logp = F.log_softmax(step, 1)
            target = torch.where(mask, policy[pos], torch.zeros((), device=dev))
            lp = -(target * logp).sum(1)
            ent = -(target * torch.log(target.clamp_min(1e-12))).sum(1)
            ce.append(lp.cpu()); kl.append((lp - ent).cpu()); top.append((step.argmax(1) == target.argmax(1)).float().cpu())
    return [torch.cat(x).numpy().astype(np.float64) for x in (ce, kl, top)]


rng = np.random.default_rng(0)
boot = rng.integers(0, G, size=(1000, G))


def ci(per_pos):
    # game-clustered bootstrap of the mean: resample games, weight each game's sum by its count
    s = np.bincount(gi, per_pos, G)
    c = np.bincount(gi, None, G)
    m = s[boot].sum(1) / c[boot].sum(1)
    return per_pos.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


first = None
for path in sys.argv[3:]:
    res = score(path)
    print(f"\n{path}")
    for name, v in zip(("cross-entropy", "KL", "top1"), res):
        mu, lo, hi = ci(v)
        print(f"  {name:13s} {mu:.4f} [{lo:.4f}, {hi:.4f}]")
    if first is None:
        first = res
    else:
        for name, v, f in zip(("cross-entropy", "top1"), (res[0], res[2]), (first[0], first[2])):
            mu, lo, hi = ci(v - f)
            print(f"  vs first network: {name} {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]")
