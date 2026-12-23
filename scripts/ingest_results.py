"""Validate external evidence using the frozen study code, then publish a compact copy."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unlearnlab.exchange import ingest, require
from unlearnlab.common import ROOT, read, atomic, digest

NAMES = {"sisa_after": "SISA replay", "finetune": "Fine-tuning", "ascent": "Regularized ascent"}


def study_table(data):
    lines = [
        "| Update | Reference | Test accuracy | Δ forget (pp) | Δ AUC | Deletion (s) | Decision |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for key, name in NAMES.items():
        row = data["summary"][key]
        m = row["metrics"]

        def estimate(metric, scale, places):
            stat = m[metric]
            value, lo, hi = (v * scale for v in [stat["mean"], *stat["ci95"]])
            return f"{value:.{places}f} [{lo:.{places}f}, {hi:.{places}f}]"

        ref = "Fresh SISA" if key == "sisa_after" else "RETRAIN"
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    ref,
                    f"{m['test']['mean']:.2%}",
                    estimate("delta_forget", 100, 2),
                    estimate("delta_auc", 1, 4),
                    estimate("deletion_s", 1, 2),
                    row["decision"]["verdict"],
                ]
            )
            + " |"
        )
    return lines


def update_readme(folder, data):
    """Change only the maintained results block in the default checkout."""
    if folder.resolve() != (ROOT / "results/full").resolve():
        return
    path = ROOT / "README.md"
    before, start, rest = path.read_text().partition("<!-- BEGIN VERIFIED STUDY -->")
    _, end, after = rest.partition("<!-- END VERIFIED STUDY -->")
    if not start or not end:
        return
    summary = data["summary"]
    ctrl = [summary[k]["decision"]["control"]["mean"] for k in ("finetune", "sisa_after")]
    lines = [
        "",
        f"**CIFAR-10 · {data['resolved']['architecture']} · three paired seeds · one 2,250-image deletion.** "
        "Deltas compare each update with its matched reference. Forget accuracy measures correct predictions on deleted examples. "
        "Differences in accuracy use percentage points (pp). Brackets show 95% t intervals across seeds.",
        "",
        *study_table(data),
        "",
        f"Control gaps on the primary membership audit were {ctrl[0]:+.4f} AUC for single models and {ctrl[1]:+.4f} for ensembles. "
        "The prespecified privacy check requires an absolute gap of at least 0.03 and a 95% interval excluding zero.",
        "",
        "[Seed results and control checks](results/full/AUDIT.md) · [Validated claims](results/full/CLAIMS.md)",
        "",
    ]
    atomic(path, (before + start + "\n".join(lines) + end + after).encode())


def full_snapshot(folder, archive):
    """Preserve the byte-for-byte evidence digest and omit the private run journal."""
    original = folder / "evidence.json"
    raw = original.read_bytes()
    data = json.loads(raw)
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    require(gzip.decompress(compressed) == raw, "Evidence compression failed")
    atomic(folder / "evidence.json.gz", compressed)
    # This is the temporary import copy. The uploaded archive is always read-only.
    original.unlink()
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["run_id", "stage", "seed", "elapsed_s", "exit_code"])
    with zipfile.ZipFile(archive) as z:
        events = map(json.loads, z.read("runs.jsonl").splitlines())
        ids = {r["run_id"] for r in data["runs"]}
        for event in events:
            if event.get("status") != "PASS" or event.get("stage") not in (
                "data",
                "selection",
                "training / audit",
            ):
                continue
            rid = event["run_id"]
            if event["stage"] == "training / audit" and rid not in ids:
                continue
            require(
                len(rid) == 32 and all(c in "0123456789abcdef" for c in rid), "Invalid stage ID"
            )
            writer.writerow(
                [
                    rid,
                    event["stage"],
                    int(event["seed"]),
                    float(event["elapsed_s"]),
                    int(event["exit_code"]),
                ]
            )
    atomic(folder / "stages.csv", stream.getvalue().encode())
    s = data["summary"]
    replay = s["sisa_after"]["metrics"]
    fresh = s["sisa_fresh"]["metrics"]
    agreement = sum(r["methods"]["sisa_after"]["agreement"] for r in data["runs"])
    claims = [
        "# Résumé bullets supported by the full run",
        "",
        "- Built a CIFAR-10 unlearning benchmark covering a fixed 2,250-image deletion, three paired training seeds, seven model records per seed and two membership audits.",
        f"- Verified SISA replay against fresh SISA within 1e-6 on {agreement}/3 seeds and measured mean deletion costs of {replay['deletion_s']['mean']:.2f} s for replay and {fresh['deletion_s']['mean']:.2f} s for rebuilding.",
        f"- Evaluated three membership scores with paired bootstrap intervals and measured control gaps of {s['finetune']['decision']['control']['mean']:+.4f} and {s['sisa_after']['decision']['control']['mean']:+.4f} AUC against a prespecified 0.03 threshold.",
        "",
        "The last two gaps use the primary negative-loss score for the single model and the ensemble. "
        "No formal privacy or deletion guarantee follows from this benchmark.",
        "",
        "Sources include the [seed-level audit](AUDIT.md), [metrics](metrics.csv) and [run IDs](provenance.json).",
        "",
    ]
    atomic(folder / "CLAIMS.md", "\n".join(claims).encode())
    report = folder / "AUDIT.md"
    text = report.read_text().replace(
        "Request **all**.",
        "Primary request **random5** (2,250 of 45,000). Timing probes are separate.",
    )
    text = text.replace("in evidence.json.", "in evidence.json.gz after decompression.")
    atomic(report, text.encode())
    return data


def publish(archive, dest, expected):
    """Publish to the repository atomically. Keep alternate review directories in raw format."""
    if dest.resolve() != (ROOT / "results").resolve():
        return ingest(archive, dest, expected)
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = ingest(archive, Path(tmp), expected)
        target = dest / folder.name
        if target.exists():
            gz = target / "evidence.json.gz"
            raw = (
                gzip.decompress(gz.read_bytes())
                if gz.exists()
                else (target / "evidence.json").read_bytes()
            )
            expected_hash = read(target / "provenance.json")["evidence_sha256"]
            require(
                digest(raw) == expected_hash and raw == (folder / "evidence.json").read_bytes(),
                "Conflicting duplicate profile",
            )
            return target
        if folder.name == "full":
            data = full_snapshot(folder, archive)
        folder.rename(target)
        if target.name == "full":
            update_readme(target, data)
        return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", help="Defaults to the adjacent .sha256 file")
    p.add_argument("--dest", type=Path, default=ROOT / "results")
    a = p.parse_args()
    sha = a.sha256 or a.archive.with_suffix(".sha256").read_text().split()[0]
    print("Accepted", publish(a.archive, a.dest, sha))
