from dataclasses import replace
from .training import blank
from .unlearning import Output


def affected(plan, ids):
    earliest = {}
    for row in ids:
        sh, sl = int(plan.shard[row]), int(plan.slice[row])
        earliest[sh] = min(earliest.get(sh, sl), sl)
    return earliest


def ensemble(engine, job, kind, base=None, initial=None):
    """Replay and fresh share cumulative training, only replay can read base states."""
    before = kind == "sisa_before"
    replay = kind == "sisa_after"
    if not (before or replay or kind == "sisa_fresh"):
        raise ValueError(kind)
    job = replace(job, method="sisa")
    starts = affected(engine.plan, job.forget) if replay else {}
    stats = blank()
    states = []
    records = []
    for sh in range(engine.cfg["shards"]):
        boundary = None
        if replay:
            if sh not in starts:
                states.append(base.state[sh])
                continue
            epoch = starts[sh] * engine.cfg["slice_epochs"][engine.arch]
            store = engine.store(f"pre/sisa_before/{sh}", initial, sh)

            def boundary(s=store, e=epoch):
                return s.load(e)[0]

        path = f"pre/{kind}/{sh}" if before else f"post/{job.request}/{kind}/{sh}"
        part = engine.fit(path, job, sh, boundary, pin=before)
        states.append(part.state)
        records.append({"shard": sh, **part.provenance, "stats": part.stats})
        for k, v in part.stats.items():
            if k in {"peak_gpu_bytes", "max_grad"}:
                if v is not None:
                    stats[k] = max(stats[k] or 0, v)
            else:
                stats[k] += v
    return Output(states, stats, {"earliest": starts, "shards": records})
