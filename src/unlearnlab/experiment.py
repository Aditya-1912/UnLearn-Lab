"""Run one paired seed. Predictions stay local except for aggregate reference diagnostics."""

import numpy as np
from .attacks import audit, groups
from .data import partition
from .metrics import REFERENCES, CONTROLS, paired, utility, divergence
from .sisa import ensemble
from .training import clock, seconds
from .unlearning import Job
from .common import digest, encode, atomic


def required(method, scenario):
    if scenario.startswith("probe"):
        return {"sisa_before"}
    keys = set(REFERENCES) if method == "all" else {method, CONTROLS[method], REFERENCES[method]}
    if "sisa_after" in keys or method == "all":
        keys.update(("original", "retrain"))
    return keys


def evaluate(engine, resolved, seed, method, scenario, run_id, path):
    plan = engine.plan
    cfg = engine.cfg
    keys = required(method, scenario)
    primary = scenario in ("all", "random5", "development")
    quick = resolved["profile"] == "quick"
    request = "development" if quick else "random5"
    ids = plan.requests[request]
    retain = partition(plan.train, ids)
    initial = Job("sisa", seed, "all", plan.train, np.array([], dtype=int), {})
    outs = {}
    if "original" in keys:
        outs["original"] = engine.fit(
            "pre/original", Job("original", seed, "all", plan.train, initial.forget, {})
        )
    if "retrain" in keys:
        outs["retrain"] = engine.fit("post/retrain", Job("retrain", seed, request, retain, ids, {}))
    if "sisa_before" in keys:
        outs["sisa_before"] = ensemble(engine, initial, "sisa_before")
    probes = []
    if method in ("all", "sisa_after") and scenario != "random5" and scenario != "development":
        for n in cfg["probes"]:
            name = f"probe{n}"
            if scenario not in ("all", name):
                continue
            probe = plan.requests[name]
            job = Job("sisa", seed, name, partition(plan.train, probe), probe, {})
            out = ensemble(engine, job, "sisa_after", outs["sisa_before"], initial)
            probes.append(
                dict(
                    request=name,
                    request_id=plan.request_id(name),
                    count=n,
                    deletion_s=seconds(out.stats),
                    work=out.stats,
                    details=out.provenance,
                )
            )
    data = dict(
        run_id=run_id,
        seed=seed,
        request=request if primary else scenario,
        request_id=plan.request_id(request if primary else scenario),
        probes=probes,
        methods={},
    )
    if not primary:
        return data
    for key in ("sisa_fresh", "sisa_after", "finetune", "ascent"):
        if key not in keys:
            continue
        print(f"Seed {seed} · {key}", flush=True)
        job = Job(key, seed, request, retain, ids, resolved["updates"].get(key, {}))
        if key.startswith("sisa"):
            outs[key] = ensemble(engine, job, key, outs.get("sisa_before"), initial)
        else:
            job.start = outs["original"].state
            outs[key] = engine.fit(f"post/{key}", job)
    sets = groups(plan, ids, quick)
    data["audit_id"] = digest(encode({k: plan.ids(v) for k, v in sets.items()}))
    # Quick diagnostics reserve half of validation for unseen examples. Never predict on test.
    heldout = (
        np.random.default_rng(831).choice(plan.val, len(plan.val) // 2, replace=False)
        if quick
        else plan.test
    )
    rows = np.arange(plan.test[0] if quick else len(plan.labels))
    predictions = {}
    utilities = {}
    latency = {}
    for key, out in outs.items():
        prob, t = engine.predict(out.state if isinstance(out.state, list) else [out.state], rows)
        if quick:
            prob = np.vstack([prob, np.zeros((len(plan.test), 10))])
        predictions[key] = prob
        latency[key] = t * 1000 / len(rows)
        utilities[key] = utility(prob, plan, ids, heldout)
        if key in ("retrain", "sisa_fresh"):
            import io

            buf = io.BytesIO()
            np.save(buf, prob[np.r_[ids, heldout]], allow_pickle=False)
            atomic(path / f"{key}.npy", buf.getvalue(), True)
    data["evaluation_split"] = (
        "validation diagnostic" if quick else "synthetic" if plan.smoke else "test"
    )
    for key, out in outs.items():
        start = clock(engine.device)
        ref = REFERENCES[key]
        ctrl = CONTROLS[key]
        a, b, r = predictions[key], predictions[ctrl], predictions[ref]
        u = utilities[key]
        d = paired(u, utilities[ref])
        attacks = audit(a, b, r, plan, sets, cfg["bootstrap"], seed)
        d["auc"] = attacks["forget"]["negative_loss"]["delta_auc"]
        deletion = 0.0 if key == ctrl else seconds(out.stats)
        record = dict(
            reference=ref,
            control=ctrl,
            utility=u,
            delta=d,
            over_forgetting=d["forget"] < -cfg["margins"]["forget"],
            class_delta=[x - y for x, y in zip(u["per_class"], utilities[ref]["per_class"])],
            js=divergence(a, r, ids, heldout),
            audit=attacks,
            work=out.stats,
            provenance=out.provenance,
            deletion_s=deletion,
            speedup=seconds(outs[ref].stats) / deletion if deletion else None,
            ms_per_image=latency[key],
            audit_s=clock(engine.device) - start,
        )
        if key == "sisa_after":
            error = float(np.abs(a - r).max())
            record.update(
                max_probability_error=error,
                agreement=error <= cfg["tolerance"],
                vs_retrain=paired(u, utilities["retrain"]),
                vs_retrain_speedup=seconds(outs["retrain"].stats) / deletion,
            )
        data["methods"][key] = record
    return data
