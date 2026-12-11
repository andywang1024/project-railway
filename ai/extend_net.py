"""Gives a network the extended observation layout (--obs-ext, engine/src/observation.ts
encodeExt) without changing what it computes: the new inputs get zero weights, so they
start to matter only as training moves them.
Usage: python extend_net.py IN.json OUT.json [--obs-ext] [--obs-beer]
"""

import argparse
import json
import subprocess
from pathlib import Path

import torch

import net as netlib

ENGINE = Path(__file__).resolve().parent.parent / "engine"


def layouts():
    out = subprocess.run(
        ["node", "-e", "import('./src/observation.ts').then((o) => console.log(JSON.stringify("
         "{base: o.obsLayoutHash(), ext: o.obsLayoutHash(true), obsExt: o.OBS_EXT_SIZE, beer: o.obsLayoutHash(2), obsBeer: o.OBS_BEER_SIZE})))"],
        cwd=ENGINE, check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def extend(old, obs_size):
    new = netlib.Net(obs_size, old.policy_size, old.hidden, old.n_blocks)
    new.load_state_dict({k: v for k, v in old.state_dict().items() if not k.startswith("inp.")}, strict=False)
    with torch.no_grad():
        new.inp.weight.zero_()
        new.inp.weight[:, : old.obs_size] = old.inp.weight
        new.inp.bias.copy_(old.inp.bias)
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--obs-ext", action="store_true")
    ap.add_argument("--obs-beer", action="store_true", help="the extended layout plus the beer-economy features (level 2)")
    args = ap.parse_args()
    lay = layouts()
    old, payload = netlib.load(args.inp)
    obs_hash, obs_size = payload["obsHash"], old.obs_size
    if args.obs_ext and obs_hash != lay["ext"]:
        if obs_hash != lay["base"]:
            raise SystemExit(f"{args.inp} has layout {obs_hash}, not the base layout {lay['base']}")
        obs_hash, obs_size = lay["ext"], lay["obsExt"]
    if args.obs_beer and obs_hash != lay["beer"]:
        if obs_hash not in (lay["base"], lay["ext"]):
            raise SystemExit(f"{args.inp} has layout {obs_hash}, not base or extended")
        obs_hash, obs_size = lay["beer"], lay["obsBeer"]
    new = extend(old, obs_size)
    x = torch.rand(64, obs_size)
    with torch.no_grad():
        a, b = old(x[:, : old.obs_size]), new(x)
        diff = max(float((u - v).abs().max()) for u, v in zip(a, b))
    print(f"inputs {old.obs_size} -> {obs_size}, max output change {diff:.2e}")
    netlib.save(new, args.out, obs_hash, payload["actionVersion"], {**payload.get("meta", {}), "extendedFrom": args.inp})
