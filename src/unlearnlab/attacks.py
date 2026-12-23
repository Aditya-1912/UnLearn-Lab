"""Black-box score audits. Higher scores predict membership for every model."""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from .data import partition, draw

SCORES = ("negative_loss", "negative_entropy", "confidence")


def scores(probs, labels):
    log = np.log(np.clip(probs, 1e-30, 1))
    return dict(
        zip(SCORES, [log[np.arange(len(labels)), labels], (probs * log).sum(1), probs.max(1)])
    )


def groups(plan, forget, quick=False):
    retain = partition(plan.train, forget)
    cal = draw(retain, min(len(retain) // 5, 1000), 830)
    unseen = plan.test
    val = plan.val
    if quick:
        unseen = draw(val, len(val) // 2, 831)
        val = np.setdiff1d(val, unseen)

    def match(pos, neg):
        rng = np.random.default_rng(832)
        left, right = [], []
        for c in range(10):
            p = pos[plan.labels[pos] == c]
            n = neg[plan.labels[neg] == c]
            size = min(len(p), len(n))
            left.extend(rng.choice(p, size, replace=False))
            right.extend(rng.choice(n, size, replace=False))
        if not left:
            raise ValueError("No matched controls")
        return np.array(left + right)

    result = {
        "calibration": match(cal, val),
        "forget": match(forget, unseen),
        "retain": match(draw(np.setdiff1d(retain, cal), len(forget), 833), unseen),
    }
    for key in ("forget", "retain"):
        if np.intersect1d(result["calibration"], result[key]).size:
            raise ValueError("Calibration leakage")
    return result


def truth(v):
    return (np.arange(len(v)) < len(v) // 2).astype(int)


def threshold(v):
    f, t, c = roc_curve(truth(v), v, drop_intermediate=False)
    return float(c[1 + np.argmax((t - f)[1:])])


def measure(v, cut):
    y = truth(v)
    f, t, _ = roc_curve(y, v, drop_intermediate=False)
    n = len(v) // 2
    tp = int((v[:n] >= cut).sum())
    fp = int((v[n:] >= cut).sum())
    auc = float(roc_auc_score(y, v))
    low = {}
    for percent in (1, 5, 10):
        alpha = percent / 100
        idx = np.nonzero(f <= alpha)[0][-1]
        ok = n * alpha >= 10
        low[str(percent)] = {
            "expected_fp": n * alpha,
            "tpr": float(t[idx]) if ok else None,
            "observed_fp": int(round(n * f[idx])) if ok else None,
            "reason": None if ok else "Fewer than ten expected false positives",
        }
    return dict(
        n_each=n,
        auc=auc,
        reversed=auc < 0.5,
        threshold=cut,
        tp=tp,
        fp=fp,
        balanced_accuracy=0.5 + (tp - fp) / (2 * n),
        advantage=(tp - fp) / n,
        roc=[f.tolist(), t.tolist()],
        low_fpr=low,
    )


def _auc_rows(v):
    # Pairwise Mann-Whitney counts, including half credit for ties.
    p, n = np.split(v, 2)
    n = np.sort(n)
    return (np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).mean() / (2 * len(n))


def bootstrap(a, b, labels, reps, seed):
    if reps < 1000:
        raise ValueError("At least 1000 resamples required")
    if np.array_equal(a, b):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    strata = truth(a) * 10 + labels
    samples = np.empty((reps, len(a)), np.int32)
    for c in np.unique(strata):
        i = np.flatnonzero(strata == c)
        samples[:, i] = rng.choice(i, (reps, len(i)))
    diffs = [_auc_rows(a[ix]) - _auc_rows(b[ix]) for ix in samples]
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def audit(current, control, reference, plan, sets, reps, seed):
    a, b, r = [scores(prob, plan.labels) for prob in (current, control, reference)]
    out = {"calibration_each": len(sets["calibration"]) // 2}
    for group in ("forget", "retain"):
        ix = sets[group]
        out[group] = {}
        for score in SCORES:
            cut = threshold(b[score][sets["calibration"]])
            val = measure(a[score][ix], cut)
            ref = r[score][ix]
            val["delta_auc"] = val["auc"] - float(roc_auc_score(truth(ref), ref))
            val["paired_bootstrap95"] = bootstrap(
                a[score][ix], ref, plan.labels[ix], reps, seed + 911
            )
            out[group][score] = val
    return out
