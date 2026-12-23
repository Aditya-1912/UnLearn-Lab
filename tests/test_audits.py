import numpy as np
import pytest
from unlearnlab.common import config
from unlearnlab.data import make_plan
from unlearnlab.attacks import scores, groups, measure, threshold, bootstrap
from unlearnlab.metrics import js
from unlearnlab.statistics import decide, summary, PASS, FAIL, UNCERTAIN, WEAK


def test_scores_roc_and_resolution():
    probs = np.array([[1, 0], [0.99, 0.01], [0.6, 0.4], [0.5, 0.5]])
    for v in scores(probs, np.zeros(4, int)).values():
        a = measure(v, threshold(v))
        assert a["auc"] == a["balanced_accuracy"] == a["advantage"] == 1
        assert a["fp"] == 0 and a["low_fpr"]["1"]["tpr"] is None
        assert measure(v[::-1], 0)["reversed"]
        assert measure(np.repeat(v, 500), 0)["low_fpr"]["1"]["tpr"] == 1
        assert bootstrap(v, v[::-1], np.zeros(4, int), 1000, 1) == [1, 1]
    assert js(probs, probs) == 0
    assert js(probs[:1], probs[:1, ::-1]) == pytest.approx(np.log(2))


@pytest.mark.parametrize("quick", [True, False])
def test_disjoint_calibration(quick):
    p = make_plan(np.arange(60000) % 10, config())
    g = groups(p, p.requests["random5"], quick)
    for k in ("forget", "retain"):
        assert not np.intersect1d(g["calibration"], g[k]).size
        assert len(np.unique(g[k])) == len(g[k])
        a, b = np.split(p.labels[g[k]], 2)
        assert np.array_equal(a, b)
        if quick:
            assert not np.intersect1d(g[k], p.test).size


def test_verdicts():
    m = config()["margins"]
    x = dict(auc=0.0, test=0.04, forget=0.01)
    assert summary([0, None])["mean"] == 0 and summary([])["mean"] is None
    assert summary([1, 2, 3])["sd"] == 1
    assert decide([x] * 3, [0.05] * 3, m)["verdict"] == PASS
    assert decide([x] * 3, [0.0] * 3, m)["privacy"] == WEAK
    assert decide([x] * 3, [0.01] * 3, m)["verdict"] == UNCERTAIN
    assert decide([x] * 2, [0.05] * 2, m)["verdict"] == UNCERTAIN
    assert decide([x, x, dict(x, forget=-0.04)], [0.05] * 3, m)["verdict"] == UNCERTAIN
    failure = decide([dict(x, test=-0.03)] * 3, [0.0] * 3, m)
    assert failure["verdict"] == FAIL and failure["interval_violations"] == ["test"]
