"""Paired comparison of arena runs that played the same deals (same --seed): per-game
difference of the candidate's win share, and of its VP margin over the table average.
python paired.py <arena dir> <tagA> <tagB> [<tagC> ...]   (each later tag compared with A)"""
import json, math, sys
from pathlib import Path

root = Path(sys.argv[1])


def load(tag):
    games = {}
    for f in sorted((root / tag).glob("chunk-*.json")):
        for g in json.loads(f.read_text()):
            s = g["seat"]
            vp = g["vp"]
            games[g["seed"]] = (g["shares"][s], vp[s] - sum(vp) / len(vp))
    return games


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n)


base = load(sys.argv[2])
bs, _ = stats([v[0] for v in base.values()])
print(f"{sys.argv[2]}: {len(base)} games, share {bs:.3f}")
for tag in sys.argv[3:]:
    other = load(tag)
    common = sorted(set(base) & set(other))
    share = [other[k][0] for k in common]
    m, ci = stats(share)
    dm, dci = stats([other[k][0] - base[k][0] for k in common])
    mm, mci = stats([other[k][1] - base[k][1] for k in common])
    same = sum(1 for k in common if other[k][0] == base[k][0]) / len(common)
    print(f"{tag}: share {m:.3f} ±{ci:.3f} | paired Δshare {dm:+.3f} ±{dci:.3f} (unpaired ±{math.hypot(ci, stats([base[k][0] for k in common])[1]):.3f}) | Δmargin {mm:+.1f} ±{mci:.1f} VP | same outcome {same:.0%}")
