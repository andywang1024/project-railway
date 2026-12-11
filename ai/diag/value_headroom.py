"""Value-head headroom (second bottleneck review 2026-11-18, section 2), from valuediag's output.
python -I value_headroom.py <valuediag.jsonl> [<more.jsonl> ...]

Each position has the network's raw value p (mover's share), the search root value r and K
continuation results c_1..c_K (mover's share, played on by the same agents from fresh
determinizations). q = E[c] is the expected outcome of our own play from the mover's view:
  excess error  E[(p - q)^2] ~= mean((p - qhat)^2) - mean(s^2 / K)   (s^2 = sample variance of c)
  signal        Var(q)       ~= var(qhat) - mean(s^2 / K)
  R^2 = 1 - excess / signal; the noise floor of one outcome is mean(s^2).
95% intervals: bootstrap over positions (one position per independent game)."""
import json
import sys

import numpy as np

rows = [json.loads(x) for f in sys.argv[1:] for x in open(f, encoding="utf8") if x.strip()]
n = len(rows)
K = np.array([len(r["cont"]) for r in rows])
me = np.array([r["me"] for r in rows])
p = np.array([r["net"][r["me"]] for r in rows])
root = np.array([r["root"][r["me"]] for r in rows])
cont = [np.array([c[r["me"]] for c in r["cont"]]) for r in rows]
qhat = np.array([c.mean() for c in cont])
s2 = np.array([c.var(ddof=1) for c in cont])
actual = np.array([r["actual"][r["me"]] for r in rows])
era = np.array([r["era"] for r in rows])
rnd = np.array([r["round"] for r in rows])
prog = np.array([r["decision"] / max(1, r["gameDecisions"]) for r in rows])
full = np.array([r["full"] for r in rows])
# margin: network aux = (my VP - mean VP) / 20; continuation truth in the same unit
aux = np.array([r["netAux"][r["me"]] * 20 for r in rows])
cmarg = [np.array([v[r["me"]] - np.mean(v) for v in r["contVp"]]) for r in rows]
mhat = np.array([m.mean() for m in cmarg])
ms2 = np.array([m.var(ddof=1) for m in cmarg])

rng = np.random.default_rng(0)


def stats(pred, truth, noise_var, idx=None):
    """excess MSE, signal variance, R^2, bias (point estimates and bootstrap 95% intervals)."""
    def one(ix):
        e = np.mean((pred[ix] - truth[ix]) ** 2) - np.mean(noise_var[ix])
        sig = np.var(truth[ix]) - np.mean(noise_var[ix])
        return e, sig, 1 - e / sig, np.mean(pred[ix] - truth[ix])
    base = np.arange(n) if idx is None else idx
    point = one(base)
    bs = np.array([one(base[b % len(base)]) for b in rng.integers(0, len(base), size=(1000, len(base)))])
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    return point, lo, hi


def show(name, pred, truth, noise_var):
    (e, sig, r2, bias), lo, hi = stats(pred, truth, noise_var)
    print(f"  {name}: excess RMSE {np.sqrt(max(e, 0)):.4f} [{np.sqrt(max(lo[0], 0)):.4f}, {np.sqrt(max(hi[0], 0)):.4f}]"
          f" | R^2 {r2:.3f} [{lo[2]:.3f}, {hi[2]:.3f}] | bias {bias:+.4f} [{lo[3]:+.4f}, {hi[3]:+.4f}]")


print(f"{n} positions, {K.min()}-{K.max()} continuations each ({K.sum()} games); full-search decisions {full.mean():.2f}")
print(f"share: signal SD(q) {np.sqrt(np.var(qhat) - np.mean(s2 / K)):.4f}, noise SD of one outcome {np.sqrt(np.mean(s2)):.4f},"
      f" noise SD of qhat {np.sqrt(np.mean(s2 / K)):.4f}")
print("value (mover's win share) against q:")
show("network value", p, qhat, s2 / K)
show("search root  ", root, qhat, s2 / K)
print(f"  sanity: mean (p - single outcome)^2 {np.mean((p - actual) ** 2):.4f} vs excess + noise"
      f" {np.mean((p - qhat) ** 2) - np.mean(s2 / K) + np.mean(s2):.4f}")
print("margin (my VP - mean VP) against continuations:")
print(f"  signal SD {np.sqrt(np.var(mhat) - np.mean(ms2 / K)):.2f} VP, noise SD of one outcome {np.sqrt(np.mean(ms2)):.2f} VP")
show("network margin", aux, mhat, ms2 / K)

print("calibration by network value (mean p / mean qhat, n):")
for a, b in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
    m = (p >= a) & (p < b)
    if m.sum() >= 5:
        se = np.sqrt(np.var(qhat[m]) / m.sum() + np.mean(s2[m] / K[m]) / m.sum())
        print(f"  [{a:.1f}, {b:.1f}): {p[m].mean():.3f} / {qhat[m].mean():.3f} +- {1.96 * se:.3f} ({m.sum()})")
print("by stage: excess RMSE network | search root, bias network (n)")
stages = [("canal r1-4", (era == 0) & (rnd <= 4)), ("canal r5+", (era == 0) & (rnd > 4)),
          ("rail r1-4", (era == 1) & (rnd <= 4)), ("rail r5+", (era == 1) & (rnd > 4))]
for name, m in stages:
    ix = np.where(m)[0]
    if len(ix) < 30:
        continue
    (e, _, r2, bias), lo, hi = stats(p, qhat, s2 / K, ix)
    (er, _, _, _), _, _ = stats(root, qhat, s2 / K, ix)
    print(f"  {name}: {np.sqrt(max(e, 0)):.4f} | {np.sqrt(max(er, 0)):.4f}, R^2 {r2:.3f}, bias {bias:+.4f} [{lo[3]:+.4f}, {hi[3]:+.4f}] ({len(ix)})")
