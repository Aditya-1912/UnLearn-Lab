"""Prospective selection. No official test rows are scored here."""

import shutil
import numpy as np
from .common import save, read, checksum, atomic
from .training import Trainer, seconds
from .unlearning import Job
from .data import partition


class Blocked(Exception):
    pass


def estimate(cfg, arch, epoch, shard, checkpoint_bytes, available):
    b = cfg["budget"]
    e = cfg["epochs"][arch]
    # Six ensembles per evaluation seed, charging every shard on all three probes.
    # Charge full-shard epochs at every slice even though early prefixes are smaller.
    cost = {
        "base_s": 3 * e * epoch,
        "retrain_s": 3 * e * epoch,
        "sisa_s": 3 * 6 * 5 * e * shard,
        "tuning_s": (3 * e + 4) * epoch,
        "updates_s": 6 * epoch,
    }
    cost["audit_s"] = sum(cost.values()) * b["audit_fraction"]
    cost["export_s"] = 60 * b["export_minutes"]
    # 35 pinned/recovery pre states, 50 post shard states, eight single states per seed.
    gib = (3 * (35 + 50 + 8) + 20) * checkpoint_bytes / 1024**3 + 0.35
    hours = sum(cost.values()) * b["safety_factor"] / 3600
    limit = min(available, b["storage_gib"])
    return dict(
        architecture=arch,
        epoch_s=epoch,
        shard_s=shard,
        components=cost,
        hours=hours,
        storage_gib=gib,
        available_gib=available,
        fits=hours <= b["gpu_hours"] and gib <= limit,
        limits=b,
    )


def select(images, plan, cfg, path, identity):
    table = path / "budget.json"
    if not table.exists():
        rows = []
        for arch in ("resnet18", "smallcnn"):
            print("Timing architecture", arch, flush=True)
            engine = Trainer(images, plan, cfg, arch, 0.05, 1, path / "pilot" / arch, identity)
            base = Job("original", 0, "all", plan.train, np.array([], dtype=int), {})
            import torch

            try:
                single = engine.fit("epoch", base)
                # One full shard epoch, using fixed assignments and seed.
                shard = engine.fit(
                    "shard",
                    Job(
                        "original",
                        0,
                        "pilot-shard",
                        plan.train[plan.shard[plan.train] == 0],
                        base.forget,
                        {},
                    ),
                )
                rows.append(
                    estimate(
                        cfg,
                        arch,
                        seconds(single.stats),
                        seconds(shard.stats),
                        single.stats["bytes_written"],
                        shutil.disk_usage(path).free / 1024**3,
                    )
                )
            except torch.cuda.OutOfMemoryError:
                print("Pilot CUDA OOM", arch, "batch", cfg["batch"], flush=True)
                rows.append(dict(architecture=arch, fits=False, reason="CUDA OOM at fixed batch"))
                torch.cuda.empty_cache()
        save(table, rows, True)
    rows = read(table)
    for row in rows:
        print(row, flush=True)
    for row in rows:
        if row["fits"]:
            return row["architecture"]
    raise Blocked("Neither architecture fits the measured GPU and storage budgets")


def tune(images, plan, cfg, path, identity, arch):
    ids = plan.requests["development"]
    retain = partition(plan.train, ids)
    log = []

    def accuracy(engine, out, rows):
        probs, _ = engine.predict([out.state], rows)
        return float((probs.argmax(1) == plan.labels[rows]).mean())

    def engine_for(lr):
        return Trainer(images, plan, cfg, arch, lr, cfg["epochs"][arch], path / "tune", identity)

    choices = []
    for i, lr in enumerate(cfg["base_trials"]):
        engine = engine_for(lr)
        out = engine.fit(
            f"pre/base{i}", Job("original", 0, "all", plan.train, np.array([], int), {})
        )
        score = accuracy(engine, out, plan.val)
        choices.append((score, lr, out))
        log.append(dict(method="original", lr=lr, validation=score, stats=out.stats))
    _, lr, base = max(choices, key=lambda r: r[0])
    engine = engine_for(lr)
    ref = engine.fit("post/reference", Job("retrain", 0, "development", retain, ids, {}))
    targets = [accuracy(engine, ref, x) for x in (plan.val, ids)]
    log.append(dict(method="retrain", validation=targets[0], forget=targets[1], stats=ref.stats))
    chosen = {}
    for method, trials in cfg["trials"].items():
        results = []
        for i, recipe in enumerate(trials):
            job = Job(method, 0, "development", retain, ids, recipe, base.state)
            out = engine.fit(f"post/{method}{i}", job)
            scores = [accuracy(engine, out, x) for x in (plan.val, ids)]
            loss = sum(abs(x - y) for x, y in zip(scores, targets))
            results.append((loss, recipe))
            log.append(
                dict(
                    method=method,
                    recipe=recipe,
                    validation=scores[0],
                    forget=scores[1],
                    distance=loss,
                    stats=out.stats,
                )
            )
        chosen[method] = min(results, key=lambda r: r[0])[1]
    return dict(lr=lr, updates=chosen, trials=log, development_id=plan.request_id("development"))


def resolve(images, plan, cfg, path, identity, profile):
    frozen = path / "resolved.json"
    if frozen.exists():
        seal = path / "recipe.sha256"
        if not seal.is_file() or checksum(frozen) != seal.read_text():
            raise ValueError("Changed or unsealed recipe")
        obj = read(frozen)
        if obj["identity"] != identity:
            raise ValueError("Mismatched resolved plan")
        return obj
    if profile == "full":
        arch = select(images, plan, cfg, path, identity)
        settings = tune(images, plan, cfg, path, identity, arch)
        epochs = cfg["epochs"][arch]
    else:
        arch, epochs = ("tiny", 1) if profile == "smoke" else ("smallcnn", 2)
        settings = dict(
            lr=0.05,
            updates={
                k: dict(v[0], steps=2 if profile == "smoke" else 5)
                for k, v in cfg["trials"].items()
            },
        )
    result = dict(identity=identity, architecture=arch, epochs=epochs, profile=profile, **settings)
    save(frozen, result, True)
    atomic(path / "recipe.sha256", checksum(frozen).encode(), True)
    return result
