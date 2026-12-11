"""Would recording the fast-search positions (4x the positions from the same games) help the
value head? Proxy: from the same start, train on 25% of the recorded positions vs all of
them (same games, same number of steps), and compare held-out value loss.
python -I valuescale.py <ai dir> <init.json> <steps> --train d1 d2 ... --holdout h1 h2 ..."""
import sys

sys.path.insert(0, sys.argv[1])
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import net as netlib
import records
import train as T

ap = argparse.ArgumentParser()
ap.add_argument("ai")
ap.add_argument("init")
ap.add_argument("steps", type=int)
ap.add_argument("--train", nargs="+")
ap.add_argument("--holdout", nargs="+")
a = ap.parse_args()
dev = "cuda"
tr = T.to_device(records.load(a.train), dev)
ho_r = records.load(a.holdout)
ho = T.to_device(ho_r, dev)
n_tr, n_ho = len(tr["obs"]), len(ho["obs"])
print(f"train {n_tr} positions, holdout {n_ho}")


def holdout_metrics(model):
    model.eval()
    ce, lp_sum, top = 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, n_ho, 4096):
            idx = torch.arange(i, min(i + 4096, n_ho), device=dev)
            lp, _, _, _, t1 = T.batch_losses(model, ho, idx)
            _, vlog, _ = model(ho["obs"][idx].float())
            ce += float(-(ho["value"][idx] * F.log_softmax(vlog, 1)).sum(1).sum())
            lp_sum += float(lp) * len(idx)
            top += float(t1) * len(idx)
    model.train()
    return ce / n_ho, lp_sum / n_ho, top / n_ho


for frac in (0.25, 1.0):
    torch.manual_seed(0)
    model, _ = netlib.load(a.init, dev)
    print(f"frac {frac}: start holdout valueCE/policyCE/top1 = {[round(x, 4) for x in holdout_metrics(model)]}")
    g = torch.Generator(device="cpu").manual_seed(1)
    pool = torch.nonzero(torch.rand(n_tr, generator=g) < frac).squeeze(1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=a.steps, pct_start=0.1)
    for step in range(1, a.steps + 1):
        idx = pool[torch.randint(len(pool), (1024,), device=dev)]
        lp, lv, la, _, _ = T.batch_losses(model, tr, idx)
        loss = lp + 0.3 * lv + 0.25 * la
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % (a.steps // 4) == 0:
            print(f"  frac {frac} ({len(pool)} positions) step {step}: holdout valueCE/policyCE/top1 = {[round(x, 4) for x in holdout_metrics(model)]}")
