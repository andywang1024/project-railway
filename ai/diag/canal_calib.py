"""Value calibration of a network by era and round on held-out records (final outcome as truth).
python -I canal_calib.py <ai dir> <weights.json> <data dir> [<data dir> ...]
Prints, per era and round: mean predicted P(mover wins) vs actual, and a calibration table for
canal rounds 5-8 (the external games' overconfident stretch)."""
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
obs = r.obs
rail = obs[:, 0].astype(np.float32) > 0.5  # "era.rail"
rnd = np.rint(obs[:, 1].astype(np.float32) * 10).astype(int)  # "round/10"
p = np.zeros(n, np.float32)
with torch.no_grad():
    for i in range(0, n, 4096):
        x = torch.from_numpy(obs[i : i + 4096].astype(np.float32)).to(dev)
        _, vlog, _ = model(x)
        p[i : i + 4096] = F.softmax(vlog, 1)[:, 0].cpu().numpy()
z = r.value[:, 0]
print(f"{n} samples, {len(np.unique(r.game))} games; rounds seen {sorted(set(rnd.tolist()))}")
print("era round: mean predicted / actual (n) | samples predicted >= 0.6: mean predicted / actual (n)")
for era_name, era_mask in (("canal", ~rail), ("rail", rail)):
    for k in range(1, 9):
        m = era_mask & (rnd == k)
        if m.sum() == 0:
            continue
        h = m & (p >= 0.6)
        hs = f"{p[h].mean():.3f} / {z[h].mean():.3f} ({h.sum()})" if h.sum() > 20 else "-"
        print(f"  {era_name} r{k}: {p[m].mean():.3f} / {z[m].mean():.3f} ({m.sum()}) | {hs}")
m = ~rail & (rnd >= 5)
print("canal r5-r8 calibration: bin -> mean predicted / actual / count")
for lo in np.arange(0, 1, 0.1):
    b = m & (p >= lo) & (p < lo + 0.1)
    if b.sum() > 20:
        print(f"  {lo:.1f}-{lo + 0.1:.1f}: {p[b].mean():.3f} / {z[b].mean():.3f} / {b.sum()}")
