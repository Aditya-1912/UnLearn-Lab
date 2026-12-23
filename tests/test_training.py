from dataclasses import replace
import numpy as np
import pytest
import torch
from unlearnlab.common import config
from unlearnlab.data import dataset, partition
from unlearnlab.models import Images, model
from unlearnlab.unlearning import objective, Job
from unlearnlab.training import Trainer
from unlearnlab.sisa import ensemble, affected


@pytest.fixture
def engine(tmp_path):
    torch.set_num_threads(1)
    c = config()
    x, p = dataset(None, c, True)
    return Trainer(Images(x, p.labels, "cpu"), p, c, "tiny", 0.05, 3, tmp_path, "fixture")


def test_exact_replay_and_unchanged(engine):
    p = engine.plan
    initial = Job("sisa", 1, "all", p.train, np.array([], dtype=int), {})
    old = ensemble(engine, initial, "sisa_before")
    ids = np.array([np.where((p.shard == 2) & (p.slice == s))[0][0] for s in [4, 2]])
    assert affected(p, ids) == {2: 2}
    job = replace(initial, request="two", retain=partition(p.train, ids), forget=ids)
    post = ensemble(engine, job, "sisa_after", old, initial)
    fresh = ensemble(engine, job, "sisa_fresh")
    assert post.stats["steps"] == 3
    for i in range(5):
        if i != 2:
            assert post.state[i] is old.state[i]
        assert all(torch.equal(a, fresh.state[i][k]) for k, a in post.state[i].items())


def test_resume_corruption(engine):
    p = engine.plan
    job = Job("original", 2, "all", p.train, np.array([], dtype=int), {})
    complete = engine.fit("one", job)
    engine.fit("two", job, stop=2)
    path, _ = next(engine.store("two", job).versions())
    path.write_bytes(b"short")
    with pytest.raises(ValueError):
        engine.store("two", job).load(2)
    resumed = engine.fit("two", job)
    assert resumed.stats["steps"] == complete.stats["steps"]
    assert all(torch.equal(a, complete.state[k]) for k, a in resumed.state.items())
    assert engine.fit("two", job).provenance["cached"]
    with pytest.raises(ValueError):
        engine.fit("two", replace(job, seed=5))


def test_update_direction():
    m = model("tiny")
    x = torch.randn(4, 3, 32, 32)
    y = torch.arange(4)
    origin = {k: v.detach().clone() for k, v in m.named_parameters()}
    a, b = [
        torch.autograd.grad(objective(k, m, x, y, origin, 1), tuple(m.parameters()))
        for k in ("finetune", "ascent")
    ]
    assert all(torch.isfinite(i).all() and torch.equal(i, -j) for i, j in zip(a, b))
    with torch.no_grad():
        next(m.parameters()).add_(0.1)
    assert objective("ascent", m, x, y, origin, 1) > objective("ascent", m, x, y, origin, 0)
