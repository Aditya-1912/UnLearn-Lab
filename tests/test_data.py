import numpy as np
import pytest
from unlearnlab.common import config
from unlearnlab.data import make_plan, partition


def test_frozen_population():
    labels = np.arange(60000) % 10
    a, b = [make_plan(labels, config()) for _ in range(2)]
    assert a.request_id("random5") == b.request_id("random5")
    assert np.array_equal(a.slice, b.slice) and np.array_equal(a.shard, b.shard)
    assert len(a.train) == 45000 and len(a.val) == 5000 and len(a.test) == 10000
    assert not set(a.train) & set(a.val) and not set(a.test) & set(a.train)
    assert len(a.requests["random5"]) == 2250
    assert not np.intersect1d(*list(a.requests.values())[:2]).size
    assert all(
        ((a.shard == sh) & (a.slice == sl)).sum() == 1800 for sh in range(5) for sl in range(5)
    )


@pytest.mark.parametrize("ids", [[1, 1], [3], [-1], [1.0], [], [0, 1, 2]])
def test_invalid(ids):
    with pytest.raises(ValueError):
        partition(np.arange(3), ids)
