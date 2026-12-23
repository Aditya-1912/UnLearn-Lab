import argparse
import fcntl
import os
import platform
import sys
import time
import uuid
from importlib.metadata import version
from pathlib import Path
import torch
from .budget import resolve, Blocked
from .common import config, digest, encode, source_id, revision, atomic, read, save, checksum
from .data import dataset
from .experiment import evaluate
from .metrics import REFERENCES
from .models import Images
from .training import Trainer, seed_all


def arguments():
    p = argparse.ArgumentParser(description="Reproduce a recorded deletion protocol")
    p.add_argument("--profile", choices=["smoke", "quick", "full"], default="smoke")
    p.add_argument("--method", choices=["all", *REFERENCES], default="all")
    p.add_argument(
        "--scenario",
        choices=["all", "random5", "development", "probe1", "probe10", "probe100"],
        default="all",
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--output", type=Path, default=Path("runs"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.seed is not None and a.seed not in config()["seeds"][a.profile]:
        p.error("Seed outside the frozen profile")
    if a.scenario.startswith("probe") and a.method not in {"sisa_after", "all"}:
        p.error("Timing probes only apply to SISA replay")
    if (a.scenario == "development" and a.profile != "quick") or (
        a.scenario == "random5" and a.profile == "quick"
    ):
        p.error("Quick uses development only. Smoke and full use random5.")
    return a


def environment(device):
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        device=device,
        hardware=torch.cuda.get_device_name()
        if device == "cuda" and torch.cuda.is_available()
        else platform.processor() or platform.machine(),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        deterministic=True,
        cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        hash_seed=os.getenv("PYTHONHASHSEED"),
        versions={
            p: version(p)
            for p in ["torch", "torchvision", "numpy", "scipy", "scikit-learn", "pandas", "PyYAML"]
        },
    )


def log(path, record):
    with path.open("ab") as f:
        f.write(encode(record) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def run(a):
    from .reporting import publish

    cfg = config()
    if a.profile == "quick":
        cfg["slice_epochs"]["smallcnn"] = 1
    if a.profile == "smoke":
        cfg["batch"] = 32
    device = "cpu" if a.profile == "smoke" else "cuda"
    torch.set_num_threads(min(2, torch.get_num_threads()))
    seed_all(0)
    meta = dict(
        schema=cfg["schema"],
        profile=a.profile,
        source=source_id(),
        revision=revision(),
        config_hash=digest(encode(cfg)),
        environment=environment(device),
    )
    identity = digest(encode({k: v for k, v in meta.items() if k != "revision"}))
    root = a.output / a.profile / identity[:16]
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    journal = root / "runs.jsonl"
    print("Workspace", root, flush=True)
    started = time.monotonic()
    stage = "data"
    event = dict(**meta, run_id=uuid.uuid4().hex, seed=0, scenario=a.scenario, method=a.method)
    log(journal, dict(event, status="RUNNING", stage=stage))
    try:
        x, plan = dataset(a.data, cfg, a.profile == "smoke")
        manifest = encode(plan.manifest())
        meta["data_hash"] = digest(manifest)
        if not plan.smoke and meta["data_hash"] != cfg["manifest_sha256"]:
            raise ValueError("Official manifest mismatch")
        atomic(root / "data.json", manifest, True)
        save(root / "config.json", cfg, True)
        meta["request_ids"] = {k: plan.request_id(k) for k in plan.requests}
        event.update(meta)
        stage = "selection"
        if a.prepare_only:
            print("Verified data", meta["data_hash"], meta["request_ids"])
            log(
                journal,
                dict(
                    event,
                    status="PASS",
                    stage="data",
                    elapsed_s=time.monotonic() - started,
                    exit_code=0,
                ),
            )
            return
        images = Images(x, plan.labels, device)
        resolved = resolve(images, plan, cfg, root, identity, a.profile)
        meta["resolved_hash"] = checksum(root / "resolved.json")
        log(
            journal,
            dict(
                event,
                status="PASS",
                stage=stage,
                elapsed_s=time.monotonic() - started,
                exit_code=0,
                artifacts={"resolved.json": meta["resolved_hash"]},
            ),
        )
        results = []
        seeds = cfg["seeds"][a.profile]
        for seed in seeds:
            path = root / f"seed{seed}"
            path.mkdir(exist_ok=True)
            name = f"{a.method}-{a.scenario}"
            marker = path / f"{name}.done"
            if marker.exists():
                done = read(marker)
                report = path / (done["run_id"] + ".json")
                if (
                    checksum(report) != done["sha256"]
                    or done["resolved_hash"] != meta["resolved_hash"]
                    or any(checksum(path / k) != sha for k, sha in done["predictions"].items())
                ):
                    raise ValueError("Completed record integrity error")
                results.append(read(report))
                continue
            if a.seed is not None and seed != a.seed:
                continue
            stage = "training / audit"
            started = time.monotonic()
            event = dict(
                **meta, run_id=uuid.uuid4().hex, seed=seed, scenario=a.scenario, method=a.method
            )
            log(journal, dict(event, status="RUNNING", stage=stage))
            print("Starting", event["run_id"], "seed", seed, flush=True)
            engine = Trainer(
                images,
                plan,
                cfg,
                resolved["architecture"],
                resolved["lr"],
                resolved["epochs"],
                path,
                identity,
            )
            result = evaluate(engine, resolved, seed, a.method, a.scenario, event["run_id"], path)
            report = path / (event["run_id"] + ".json")
            save(report, result, True)
            sha = checksum(report)
            if sha != digest(encode(result)):
                raise IOError("Result checksum mismatch")
            artifacts = {report.name: sha, **{f.name: checksum(f) for f in path.glob("*.npy")}}
            log(
                journal,
                dict(
                    event,
                    status="PASS",
                    stage=stage,
                    exit_code=0,
                    elapsed_s=time.monotonic() - started,
                    artifacts=artifacts,
                ),
            )
            save(
                marker,
                dict(
                    run_id=event["run_id"],
                    sha256=sha,
                    resolved_hash=meta["resolved_hash"],
                    predictions={k: v for k, v in artifacts.items() if k.endswith(".npy")},
                ),
                True,
            )
            results.append(result)
        stage = "report"
        started = time.monotonic()
        event = dict(
            **meta, run_id=uuid.uuid4().hex, seed=a.seed, scenario=a.scenario, method=a.method
        )
        publish(root, meta, cfg, resolved, results, a.method, a.scenario)
        log(
            journal,
            dict(
                event, status="PASS", stage=stage, exit_code=0, elapsed_s=time.monotonic() - started
            ),
        )
    except BaseException as e:
        status = "BLOCKED" if isinstance(e, Blocked) else "FAIL"
        reason = (
            "CUDA OOM, unchanged effective batch required"
            if isinstance(e, torch.cuda.OutOfMemoryError)
            else type(e).__name__
        )
        log(
            journal,
            dict(
                event,
                status=status,
                stage=stage,
                reason=reason,
                exit_code=2 if status == "BLOCKED" else 1,
                elapsed_s=time.monotonic() - started,
            ),
        )
        print(status, stage, reason, event["run_id"], file=sys.stderr)
        raise
    finally:
        lock.close()


def main():
    a = arguments()
    desired = a.profile
    try:
        if desired != "smoke" and not torch.cuda.is_available() and not a.prepare_only:
            raise Blocked("CUDA unavailable")
        run(a)
    except Blocked as e:
        print(
            f"{desired} BLOCKED: {e}. GPU training, timing, audits and study verdicts pending.",
            flush=True,
        )
        a.profile, a.scenario, a.method, a.seed = "smoke", "all", "all", None
        run(a)
        print(f"{desired} BLOCKED | smoke only")


if __name__ == "__main__":
    main()
