"""Style statistics of self-play data dirs (engine-rs chunk-*.json "feat", style.rs features):
per seat played by the dir's own network (league seats left out), mean flipped resource tiles
(coal/iron/brewery), flipped level 2+ tiles, flipped pottery tiles, merchant bonuses, VP;
mean +- 1.96 standard errors over games. Data with "flips" (probe build) adds flipped tiles per
industry.
python -I style_feat.py <data dir> [<data dir> ...]"""
import json
import math
import sys
from pathlib import Path

NAMES = ["res flips", "lvl2+ flips", "pottery", "merch bonus", "VP"]
INDUSTRIES = ["cotton", "coal", "iron", "goods", "pottery", "brewery"]


def games(d):
    for f in sorted(Path(d).glob("chunk-*.json")):
        for g in json.loads(f.read_text(encoding="utf8")):
            if "feat" not in g:
                raise SystemExit(f"{f}: no feat (data from an engine without style.rs)")
            league = {int(q) for q in g.get("league", {})}
            yield g, [q for q in range(len(g["vp"])) if q not in league]


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1))
    return m, 1.96 * sd / math.sqrt(n)


def table(names, rows_of):
    print(f"{'data':40s} games | " + " | ".join(f"{x:>13s}" for x in names))
    for d in sys.argv[1:]:
        rows = rows_of(d)
        if rows is None:
            continue
        cells = [mean_ci([r[k] for r in rows]) for k in range(len(names))]
        print(f"{str(d)[-40:]:40s} {len(rows):5d} | " + " | ".join(f"{m:6.2f} +-{e:4.2f}" for m, e in cells))


def feat_rows(d):
    rows = [[sum(g["feat"][q][k] for q in own) / len(own) for k in range(4)] + [sum(g["vp"][q] for q in own) / len(own)] for g, own in games(d)]
    return rows or None


def flip_rows(d):
    rows = [[sum(g["flips"][q][k] for q in own) / len(own) for k in range(6)] for g, own in games(d) if "flips" in g]
    return rows or None


table(NAMES, feat_rows)
if any(flip_rows(d) for d in sys.argv[1:]):
    print("flipped tiles per industry on the final board:")
    table(INDUSTRIES, flip_rows)
