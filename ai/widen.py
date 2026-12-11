"""Grows a network to more hidden units and blocks without changing what it computes.

New hidden units get random incoming weights and zero outgoing weights, and new blocks
have a zero second layer (a block is h -> relu(h + fc2(relu(fc1 h))), and h >= 0, so a
zero fc2 is the identity). Training then starts from the old network's play instead of
from scratch; the new units learn because their outgoing weights get gradients.
Usage: python widen.py IN.json OUT.json --hidden 512 --blocks 4
"""

import argparse

import torch

import net as netlib


def widen(old, hidden, blocks, seed=0):
    if hidden < old.hidden or blocks < old.n_blocks:
        raise ValueError("can only grow")
    torch.manual_seed(seed)
    new = netlib.Net(old.obs_size, old.policy_size, hidden, blocks)
    h = old.hidden
    with torch.no_grad():
        def grow(dst, src, out_old, in_old):
            # dst keeps its random init for rows of new units (incoming weights); columns
            # from new units (outgoing weights) are zero; the old block is copied
            dst.weight[:, in_old:] = 0
            dst.weight[:out_old, :in_old] = src.weight
            dst.bias[:out_old] = src.bias
            if out_old < dst.weight.shape[0]:
                dst.bias[out_old:] = 0

        grow(new.inp, old.inp, h, old.obs_size)
        for i, b in enumerate(new.blocks):
            if i < old.n_blocks:
                grow(b.fc1, old.blocks[i].fc1, h, h)
                grow(b.fc2, old.blocks[i].fc2, h, h)
                # the old units' residual sums must not see the new units' fc2 rows
                b.fc2.weight[h:, :] = 0
                b.fc2.bias[h:] = 0
            else:
                b.fc2.weight.zero_()
                b.fc2.bias.zero_()
        for name in ("policy", "value", "aux"):
            grow(getattr(new, name), getattr(old, name), getattr(old, name).weight.shape[0], h)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=4)
    args = ap.parse_args()
    old, payload = netlib.load(args.inp)
    new = widen(old, args.hidden, args.blocks)
    x = torch.rand(256, old.obs_size) * (torch.rand(256, old.obs_size) < 0.16)
    with torch.no_grad():
        diff = max(float((a - b).abs().max()) for a, b in zip(old(x), new(x)))
    print(f"{old.hidden}x{old.n_blocks} -> {args.hidden}x{args.blocks}, max output difference {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("widening changed the network")
    meta = {**payload.get("meta", {}), "widenedFrom": str(args.inp)}
    netlib.save(new, args.out, payload["obsHash"], payload["actionVersion"], meta)


if __name__ == "__main__":
    main()
