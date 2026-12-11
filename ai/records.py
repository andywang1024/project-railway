"""Reads the training records written by engine/tools/records.ts (format brass-records-1)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMATS = ("brass-records-1", "brass-records-2")  # 2 adds q


@dataclass
class Records:
    header: dict
    obs: np.ndarray  # f16 [n, obsSize]
    value: np.ndarray  # f32 [n, 4]
    aux: np.ndarray  # f32 [n, 4]
    q: np.ndarray  # f32 [n, 4], root search estimate (NaN where none was recorded)
    game: np.ndarray  # i32 [n]
    n_legal: np.ndarray  # i64 [n]
    start: np.ndarray  # i64 [n], first legal step of each sample in tokens/policy
    tokens: np.ndarray  # u8 [t, maxTokens]
    policy: np.ndarray  # f32 [t]

    def __len__(self):
        return len(self.obs)


def read_file(path):
    raw = Path(path).read_bytes()
    end = raw.index(b"\n") + 1
    h = json.loads(raw[:end])
    if h["format"] not in FORMATS:
        raise ValueError(f"{path}: unknown format {h['format']}")
    body = memoryview(raw)[end:]
    n, t, o = h["n"], h["t"], h["offsets"]

    def arr(name, dtype, count):
        return np.frombuffer(body, dtype=dtype, count=count, offset=o[name])

    n_legal = arr("nLegal", "<u2", n).astype(np.int64)
    return h, dict(
        obs=arr("obs", "<f2", n * h["obsSize"]).reshape(n, h["obsSize"]),
        value=arr("value", "<f4", n * h["seats"]).reshape(n, h["seats"]),
        aux=arr("aux", "<f4", n * h["seats"]).reshape(n, h["seats"]),
        q=arr("q", "<f4", n * h["seats"]).reshape(n, h["seats"]) if "q" in o else np.full((n, h["seats"]), np.nan, np.float32),
        game=arr("game", "<i4", n),
        n_legal=n_legal,
        tokens=arr("tokens", "u1", t * h["maxTokens"]).reshape(t, h["maxTokens"]),
        policy=arr("policy", "<f4", t),
    )


def load(dirs, expect_hash=None):
    """All chunks of the given self-play directories, concatenated. Records of the base
    observation layout mixed with records of the extended one (which starts with the base
    layout, header obsBase) are padded with zeros to the extended layout."""
    header, parts, layouts = None, [], {}
    for d in dirs:
        # a chunk is complete once its .json stats file exists (written last)
        for f in sorted(f for f in Path(d).glob("chunk-*.bin") if f.with_suffix(".json").exists()):
            h, p = read_file(f)
            key = {k: h[k] for k in ("actionVersion", "policySize", "maxTokens", "seats")}
            if header is None:
                header = key
            if key != header:
                raise ValueError(f"{f}: incompatible records {key} vs {header}")
            layouts[h["obsHash"]] = (h["obsSize"], h.get("obsBase", h["obsHash"]))
            parts.append((h["obsHash"], p))
    if header is None:
        raise ValueError(f"no records in {dirs}")
    # layouts grow by appending (base < extended < extended + beer), all starting with the same
    # base layout: records of smaller layouts are padded with zeros to the largest one
    obs_hash = max(layouts, key=lambda k: layouts[k][0])
    bases = {base for _, base in layouts.values()}
    if len(layouts) > 1 and len(bases) != 1:
        raise ValueError(f"incompatible observation layouts {sorted(layouts)}")
    size = layouts[obs_hash][0]
    for k, p in parts:
        if k != obs_hash:
            p["obs"] = np.concatenate([p["obs"], np.zeros((len(p["obs"]), size - p["obs"].shape[1]), p["obs"].dtype)], 1)
    header = {**header, "obsHash": obs_hash, "obsSize": size}
    parts = [p for _, p in parts]
    if expect_hash and header["obsHash"] != expect_hash:
        raise ValueError(f"records use observation layout {header['obsHash']}, expected {expect_hash}")
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    start = np.concatenate([[0], np.cumsum(cat["n_legal"])[:-1]]).astype(np.int64)
    return Records(header=header, start=start, **cat)


if __name__ == "__main__":
    import sys

    r = load(sys.argv[1:])
    sums = np.add.reduceat(r.policy, r.start)
    print(r.header)
    print(f"{len(r)} samples from {len(np.unique(r.game))} games, {len(r.policy)} legal steps (max {r.n_legal.max()} per sample)")
    print(f"policy sums {sums.min():.6f}..{sums.max():.6f}, value sums {r.value.sum(1).min():.3f}..{r.value.sum(1).max():.3f}")
    print(f"token max {r.tokens.max()} (pad = {r.header['policySize']}), obs range {r.obs.min()}..{r.obs.max()}")
