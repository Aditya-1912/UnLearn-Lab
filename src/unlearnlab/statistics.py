import numpy as np
from scipy.stats import t

PASS = "MEETS EMPIRICAL CRITERIA"
FAIL = "DOES NOT MEET CRITERIA"
UNCERTAIN = "INCONCLUSIVE"
WEAK = "UNINFORMATIVE"


def summary(values):
    x = [float(v) for v in values if v is not None and np.isfinite(v)]
    n = len(x)
    out = dict(
        n=n,
        mean=float(np.mean(x)) if n else None,
        sd=None,
        ci95=None,
        ci90=None,
        lower95=None,
        reason=None if n > 1 else "Need at least two observed seeds for intervals",
    )
    if n > 1:
        sd = out["sd"] = float(np.std(x, ddof=1))
        for level in (90, 95):
            half = float(t.ppf(0.5 + level / 200, n - 1) * sd / np.sqrt(n))
            out[f"ci{level}"] = [out["mean"] - half, out["mean"] + half]
        out["lower95"] = out["ci90"][0]
    return out


def decide(diffs, controls, margins, n=3):
    stats = {k: summary([row.get(k) for row in diffs]) for k in margins}
    control = summary(controls)
    ci = control["ci95"]
    informative = bool(
        control["n"] == n and ci and abs(control["mean"]) >= margins["auc"] and ci[0] * ci[1] > 0
    )
    failures = []
    evidence = []
    passed = True
    for k, s in stats.items():
        m = margins[k]

        def outside(x):
            return x < -m or (k != "test" and x > m)

        if s["mean"] is not None and outside(s["mean"]):
            failures.append(k)
        if s["n"] != n or not s["ci90"]:
            passed = False
            continue
        lo, hi = s["ci90"]
        if outside(lo) or outside(hi):
            passed = False
        if hi < -m or (k != "test" and lo > m):
            evidence.append(k)
    status = FAIL if failures else PASS if passed and informative else UNCERTAIN
    return dict(
        verdict=status,
        privacy="INFORMATIVE" if informative else WEAK if ci and control["n"] == n else UNCERTAIN,
        measures=stats,
        control=control,
        mean_violations=failures,
        interval_violations=evidence,
    )
