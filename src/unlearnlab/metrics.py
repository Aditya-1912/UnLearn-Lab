import numpy as np
from scipy.special import rel_entr
from .data import partition

REFERENCES = {
    "original": "retrain",
    "finetune": "retrain",
    "ascent": "retrain",
    "retrain": "retrain",
    "sisa_before": "sisa_fresh",
    "sisa_after": "sisa_fresh",
    "sisa_fresh": "sisa_fresh",
}
CONTROLS = {k: ("sisa_before" if k.startswith("sisa") else "original") for k in REFERENCES}


def js(a, b):
    mid = (a + b) / 2
    return float((rel_entr(a, mid) + rel_entr(b, mid)).sum(1).mean() / 2)


def utility(probs, p, forget, heldout):
    correct = probs.argmax(1) == p.labels
    keep = partition(p.train, forget)

    def accuracy(ids):
        return float(correct[ids].mean()) if len(ids) else None

    return dict(
        retain=accuracy(keep),
        forget=accuracy(forget),
        test=accuracy(heldout),
        gap=accuracy(keep) - accuracy(heldout),
        per_class=[accuracy(heldout[p.labels[heldout] == y]) for y in range(10)],
    )


def paired(u, r):
    return {k: u[k] - r[k] for k in ("forget", "test", "retain", "gap")}


def divergence(a, b, forget, test):
    return {k: js(a[ix], b[ix]) for k, ix in (("forget", forget), ("test", test))}
