"""Bounded, allowlisted result exchange. No model files or archive extraction."""

import json
import math
import re
import stat
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .common import ROOT, config, atomic, encode, checksum, save, digest, source_id
from .attacks import groups, SCORES
from .data import make_plan
from .metrics import REFERENCES, CONTROLS
from .reporting import aggregate, render

BASE = {
    "data.json",
    "runs.jsonl",
    "config.json",
    "resolved.json",
    "ANALYSIS_PLAN.md",
    "comparison.png",
    "roc.png",
    "metrics.csv",
    "probes.csv",
    "AUDIT.md",
    "evidence.json",
}
LIMIT = 128 * 1024**2


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unpack(path, expected=None):
    if expected is not None:
        require(checksum(path) == expected, "Outer SHA-256 mismatch")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(
            len(names) == len(set(names))
            and set(names) in [BASE | {"index.json"}, BASE | {"index.json", "budget.json"}],
            "Missing, duplicate or unsafe archive names",
        )
        require(sum(i.file_size for i in z.infolist()) <= LIMIT, "Oversize archive")
        require(all(not stat.S_ISLNK(i.external_attr >> 16) for i in z.infolist()), "Archive link")
        files = {k: z.read(k) for k in names}
    index = json.loads(files.pop("index.json"))
    require(index == {k: digest(v) for k, v in files.items()}, "Artifact digest mismatch")
    return files


def validate(files):
    from .sisa import affected

    data = json.loads(files["evidence.json"])
    encode(data)  # reject NaN and infinities
    meta = data["meta"]
    profile = meta["profile"]
    cfg = config()
    require(
        profile in cfg["seeds"] and meta["schema"] == cfg["schema"], "Unsupported schema/profile"
    )
    smoke = profile == "smoke"
    if smoke:
        cfg["batch"] = 32
    if profile == "quick":
        cfg["slice_epochs"]["smallcnn"] = 1
    require(meta["source"] == source_id(), "Incompatible source bundle")
    require(
        files["ANALYSIS_PLAN.md"] == (ROOT / "docs/ANALYSIS_PLAN.md").read_bytes(), "Plan mismatch"
    )
    require(
        encode(cfg) == files["config.json"] and digest(encode(cfg)) == meta["config_hash"],
        "Configuration mismatch",
    )
    resolved = data["resolved"]
    require(
        encode(resolved) == files["resolved.json"]
        and digest(encode(resolved)) == meta["resolved_hash"],
        "Recipe mismatch",
    )
    require(
        resolved["profile"] == profile and data["method"] == data["scenario"] == "all",
        "Incomplete selection",
    )
    require(meta["environment"]["device"] == ("cpu" if smoke else "cuda"), "Wrong device")
    if profile == "full":
        rows = json.loads(files["budget.json"])
        require(data["budget"] == rows, "Budget mismatch")
        trials = resolved["trials"]
        require(
            resolved["development_id"] == meta["request_ids"]["development"],
            "Tuning request mismatch",
        )
        require(
            [t["lr"] for t in trials if t["method"] == "original"] == cfg["base_trials"]
            and max(
                (t for t in trials if t["method"] == "original"), key=lambda t: t["validation"]
            )["lr"]
            == resolved["lr"],
            "Invalid base selection",
        )
        for key, options in cfg["trials"].items():
            batch = [t for t in trials if t["method"] == key]
            require(
                [t["recipe"] for t in batch] == options
                and min(batch, key=lambda t: t["distance"])["recipe"] == resolved["updates"][key],
                "Invalid trial selection",
            )
        require(
            [r["architecture"] for r in rows] == ["resnet18", "smallcnn"]
            and next((r["architecture"] for r in rows if r["fits"]), None)
            == resolved["architecture"]
            and len(resolved["trials"]) == 7,
            "Missing pilot or tuning",
        )
        require(
            resolved["epochs"] == cfg["epochs"][resolved["architecture"]]
            and resolved["lr"] in cfg["base_trials"]
            and all(resolved["updates"][k] in v for k, v in cfg["trials"].items()),
            "Unregistered recipe",
        )
    else:
        require(
            resolved["architecture"] == ("tiny" if smoke else "smallcnn"),
            "Incompatible architecture",
        )
    manifest = json.loads(files["data.json"])
    plan = make_plan(np.arange(550) % 10 if smoke else [r[1] for r in manifest["rows"]], cfg, smoke)
    require(
        files["data.json"] == encode(plan.manifest())
        and digest(files["data.json"]) == meta["data_hash"]
        and (smoke or meta["data_hash"] == cfg["manifest_sha256"]),
        "Data mismatch",
    )
    require(
        meta["request_ids"] == {k: plan.request_id(k) for k in plan.requests},
        "Request manifest mismatch",
    )
    runs = data["runs"]
    seeds = cfg["seeds"][profile]
    require(
        [r["seed"] for r in runs] == seeds and len({r["run_id"] for r in runs}) == len(seeds),
        "Incomplete seeds",
    )
    log = [json.loads(line) for line in files["runs.jsonl"].splitlines()]
    primary = "development" if profile == "quick" else "random5"
    sets = groups(plan, plan.requests[primary], profile == "quick")
    audit_id = digest(encode({k: plan.ids(v) for k, v in sets.items()}))
    for r in runs:
        rid = r["run_id"]
        require(
            re.fullmatch("[a-f0-9]{32}", rid)
            and r["request"] == primary
            and r["request_id"] == plan.request_id(primary)
            and r["audit_id"] == audit_id,
            "Wrong request or audit",
        )
        require(set(r["methods"]) == set(REFERENCES), "Missing comparison")
        require([p["count"] for p in r["probes"]] == cfg["probes"], "Missing probe")
        for p in r["probes"]:
            name = f"probe{p['count']}"
            starts = affected(plan, plan.requests[name])
            require(
                p["request"] == name
                and p["request_id"] == plan.request_id(name)
                and p["deletion_s"] > 0
                and p["work"]["examples"] > 0
                and encode(p["details"]["earliest"]) == encode(starts),
                "Invalid probe",
            )
        for k, item in r["methods"].items():
            ref = r["methods"][REFERENCES[k]]
            ctrl = r["methods"][CONTROLS[k]]
            require(
                item["reference"] == REFERENCES[k] and item["control"] == CONTROLS[k],
                "Wrong reference",
            )
            for field in ("test", "retain", "forget"):
                v = item["utility"][field]
                require(
                    0 <= v <= 1 and math.isclose(item["delta"][field], v - ref["utility"][field]),
                    "Utility mismatch",
                )
            require(
                len(item["utility"]["per_class"]) == 10
                and item["work"]["examples"] > 0
                and item["deletion_s"] >= 0
                and (item["deletion_s"] == 0) == (k == CONTROLS[k]),
                "Invalid work",
            )
            for group in ("forget", "retain"):
                for score in SCORES:
                    a = item["audit"][group][score]
                    b = ref["audit"][group][score]
                    require(
                        0 <= a["auc"] <= 1
                        and a["n_each"] == len(sets[group]) // 2
                        and len(a["paired_bootstrap95"]) == 2
                        and len(a["roc"]) == 2
                        and a["threshold"] == ctrl["audit"][group][score]["threshold"]
                        and math.isclose(a["delta_auc"], a["auc"] - b["auc"], abs_tol=1e-12),
                        "Invalid audit",
                    )
                    x, y = map(np.asarray, a["roc"])
                    require(
                        len(x) == len(y)
                        and x[0] == y[0] == 0
                        and x[-1] == y[-1] == 1
                        and (np.diff(x) >= 0).all()
                        and (np.diff(y) >= 0).all()
                        and math.isclose(float(np.trapezoid(y, x)), a["auc"], abs_tol=1e-10),
                        "ROC mismatch",
                    )
                    require(
                        all(
                            (point["tpr"] is None) == (a["n_each"] * int(level) < 1000)
                            for level, point in a["low_fpr"].items()
                        )
                        and set(a["low_fpr"]) == {"1", "5", "10"},
                        "Unsupported FPR",
                    )
            require(
                item["delta"]["auc"] == item["audit"]["forget"]["negative_loss"]["delta_auc"],
                "Wrong primary score",
            )
        s = r["methods"]["sisa_after"]
        require(
            encode(s["provenance"]["earliest"]) == encode(affected(plan, plan.requests[primary])),
            "Invalid replay boundaries",
        )
        require(
            s["agreement"] == (s["max_probability_error"] <= cfg["tolerance"]), "Agreement mismatch"
        )
        require(
            any(
                e["run_id"] == rid
                and e["status"] == "PASS"
                and e["seed"] == r["seed"]
                and e["exit_code"] == 0
                and all(
                    e.get(m) == meta[m]
                    for m in ["source", "config_hash", "resolved_hash", "data_hash", "environment"]
                )
                and e["artifacts"].get(rid + ".json") == digest(encode(r))
                for e in log
            ),
            "Missing run provenance",
        )
    require(
        len(data["variation"]) == (6 if profile == "full" else 0), "Missing reference variation"
    )
    require(encode(aggregate(runs, cfg, profile)) == encode(data["summary"]), "Summary mismatch")
    return data


def pack(root, dest, data):
    files = {
        k: (dest / k if (dest / k).exists() else root / k).read_bytes()
        for k in BASE - {"ANALYSIS_PLAN.md"}
    }
    files["ANALYSIS_PLAN.md"] = (ROOT / "docs/ANALYSIS_PLAN.md").read_bytes()
    if data["meta"]["profile"] == "full":
        files["budget.json"] = (root / "budget.json").read_bytes()
    files["index.json"] = encode({k: digest(v) for k, v in files.items()})
    out = root / "exports"
    out.mkdir(exist_ok=True)
    archive = out / f"UnlearnLab-{data['meta']['profile']}-{digest(files['index.json'])[:12]}.zip"
    with TemporaryDirectory(dir=out) as d:
        tmp = Path(d) / "result.zip"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for key, value in files.items():
                z.writestr(key, value)
        validate(unpack(tmp))
        if not archive.exists():
            tmp.replace(archive)
    validate(unpack(archive))
    sha = checksum(archive)
    atomic(archive.with_suffix(".sha256"), (sha + "  " + archive.name + "\n").encode())
    save(
        root / "latest.json",
        dict(archive=archive.name, sha256=sha, profile=data["meta"]["profile"]),
    )
    print("Stage                    Status")
    for k in (
        "data and recipe",
        "pilot and tuning",
        "all paired methods",
        "timing probes",
        "audits and statistics",
        "report and export",
    ):
        status = (
            "SKIPPED" if k == "pilot and tuning" and data["meta"]["profile"] != "full" else "PASS"
        )
        print(f"{k:25}{status}")
    print("Verified", archive, sha)


def ingest(path, dest, expected):
    files = unpack(path, expected)
    data = validate(files)
    profile = data["meta"]["profile"]
    target = dest / profile
    if target.exists():
        require(
            checksum(target / "evidence.json") == digest(files["evidence.json"]),
            "Conflicting duplicate profile",
        )
        return target
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) / "accepted"
        render(folder, data)
        save(
            folder / "provenance.json",
            dict(
                source=data["meta"]["source"],
                archive_sha256=checksum(path),
                evidence_sha256=checksum(folder / "evidence.json"),
                runs=[r["run_id"] for r in data["runs"]],
            ),
        )
        if profile == "full":
            stats = data["summary"]["sisa_after"]["metrics"]
            claims = [
                "- Implemented and evaluated paired deletion benchmarks on CIFAR-10.",
                f"- Measured mean SISA replay time of {stats['deletion_s']['mean']:.3f} s on the frozen deletion.",
                f"- Audited membership with mean replay negative-loss AUC of {stats['forget_negative_loss_auc']['mean']:.4f}.",
            ]
            atomic(
                folder / "CLAIMS.md",
                (
                    "\n".join(claims)
                    + "\n\nSource [audit](AUDIT.md) and [run IDs](provenance.json).\n"
                ).encode(),
            )
        folder.rename(target)
    return target
