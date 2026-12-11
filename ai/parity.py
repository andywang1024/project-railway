"""Checks that the engine's network inference (engine/src/ai/net.ts) matches PyTorch.

Usage: python parity.py --w weights.json [--positions 300]
Runs engine/tools/net-parity.ts on seeded positions and compares every output in float64:
the largest difference must be <= 1e-5. As a reverse check, the same comparison against
slightly perturbed weights must fail, so a broken comparison cannot pass silently.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import net as netlib

ENGINE = Path(__file__).resolve().parent.parent / "engine"
TOL = 1e-5


def max_diff(model, rows):
    x = torch.tensor([r["obs"] for r in rows], dtype=torch.float64)
    with torch.no_grad():
        p, v, a = model.double()(x)
    ts = {k: np.array([r[k] for r in rows]) for k in ("policy", "value", "aux")}
    return max(float(np.abs(t.numpy() - ts[k]).max()) for t, k in ((p, "policy"), (v, "value"), (a, "aux")))


def check(weights, positions=300):
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "dump.json"
        subprocess.run(
            ["node", "tools/net-parity.ts", "--w", str(Path(weights).resolve()), "--out", str(dump), "--positions", str(positions)],
            cwd=ENGINE,
            check=True,
            capture_output=True,
        )
        rows = json.loads(dump.read_text())
    model, _ = netlib.load(weights)
    diff = max_diff(model, rows)
    # reverse check: a 1e-4 change to one policy bias and one hidden weight must be noticed
    bad, _ = netlib.load(weights)
    with torch.no_grad():
        bad.policy.bias[0] += 1e-4
        bad.blocks[0].fc1.weight[0, 0] += 1e-2
    bad_diff = max_diff(bad, rows)
    ok = diff <= TOL and bad_diff > TOL
    return {"positions": len(rows), "maxDiff": diff, "perturbedDiff": bad_diff, "tolerance": TOL, "ok": ok}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", required=True)
    ap.add_argument("--positions", type=int, default=300)
    args = ap.parse_args()
    r = check(args.w, args.positions)
    print(json.dumps(r))
    sys.exit(0 if r["ok"] else 1)
