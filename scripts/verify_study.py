"""Cross-check the published full study against official labels and optional return ZIP."""

import argparse
import ast
import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unlearnlab.common import ROOT, config, read, digest, encode, source_id  # noqa: E402
from unlearnlab.attacks import groups  # noqa: E402
from unlearnlab.data import dataset  # noqa: E402
from unlearnlab.exchange import unpack, validate, require  # noqa: E402
from unlearnlab.sisa import affected  # noqa: E402
from unlearnlab.training import seconds  # noqa: E402


def compare_csv(left, right, keys):
    # Initial rendering preserves insertion order. JSON round trips sort the field names.
    def canonical(raw):
        frame = pd.read_csv(io.BytesIO(raw)).sort_values(keys).reset_index(drop=True)
        if "earliest" in frame:
            frame["earliest"] = frame["earliest"].map(
                lambda value: {int(k): v for k, v in ast.literal_eval(value).items()}
            )
        return frame.sort_index(axis=1)

    a, b = canonical(left), canonical(right)
    pd.testing.assert_frame_equal(a, b, atol=1e-12, rtol=1e-12)
    return len(b)


def check_work(plan, data):
    cfg = config()
    epochs = cfg["slice_epochs"][data["resolved"]["architecture"]]
    for name, ids in plan.requests.items():
        if name == "development":
            continue
        starts = affected(plan, ids)
        keep = np.setdiff1d(plan.train, ids)
        counts = [
            np.count_nonzero((plan.shard[keep] == sh) & (plan.slice[keep] <= sl))
            for sh, first in starts.items()
            for sl in range(first, cfg["slices"])
        ]
        for run in data["runs"]:
            m = (
                run["methods"]["sisa_after"]
                if name == "random5"
                else next(v for v in run["probes"] if v["request"] == name)
            )
            require(m["work"]["examples"] == sum(counts) * epochs, "Replay example count")
            batch = cfg["batch"]
            require(
                m["work"]["steps"] == sum((k + batch - 1) // batch for k in counts) * epochs,
                "Replay step count",
            )
            require(np.isclose(m["deletion_s"], seconds(m["work"])), "Replay cost")
        print(name, starts, sum(counts) * epochs, "examples per seed")


def verify(folder, archive, cache):
    provenance = read(folder / "provenance.json")
    packed = folder / "evidence.json.gz"
    raw = (
        gzip.decompress(packed.read_bytes())
        if packed.exists()
        else (folder / "evidence.json").read_bytes()
    )
    require(digest(raw) == provenance["evidence_sha256"], "Evidence digest")
    d = json.loads(raw)
    require(d["meta"]["source"] == source_id() == provenance["source"], "Study source")
    require([r["run_id"] for r in d["runs"]] == provenance["runs"], "Run IDs")
    _, plan = dataset(cache, config())
    manifest = encode(plan.manifest())
    require(
        digest(manifest) == d["meta"]["data_hash"] == config()["manifest_sha256"],
        "Official manifest",
    )
    if archive:
        files = unpack(archive, provenance["archive_sha256"])
        validate(files)
        require(
            raw == files["evidence.json"] and manifest == files["data.json"], "Return data mismatch"
        )
        for f, key in (("metrics.csv", "method"), ("probes.csv", "count")):
            n = compare_csv(files[f], (folder / f).read_bytes(), ["seed", key])
            print(f, n, "rows matched")
    sets = groups(plan, plan.requests["random5"])
    for k, ix in sets.items():
        a, b = np.split(ix, 2)
        require(
            np.array_equal(plan.labels[a], plan.labels[b]) and len(set(ix)) == len(ix),
            "Unmatched groups",
        )
        require(
            k == "calibration" or not np.intersect1d(sets["calibration"], ix).size,
            "Calibration leak",
        )
        print(k, len(a), len(b))
    check_work(plan, d)
    print("Verified full study", provenance["evidence_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    args = p.parse_args()
    verify(ROOT / "results/full", args.archive, args.data)
