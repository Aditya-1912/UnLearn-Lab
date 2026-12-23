"""Regression tests for the accepted study. No CIFAR download or GPU required."""

import csv

import numpy as np
import pytest
from scipy.stats import t

from pages.views import load_verified
from unlearnlab.common import ROOT, source_id
from unlearnlab.reporting import aggregate
from unlearnlab.common import config


@pytest.fixture(scope="module")
def study():
    return load_verified(ROOT / "results/full", "full")


def test_frozen_results(study):
    assert study["meta"]["source"] == source_id()
    assert [r["seed"] for r in study["runs"]] == [1, 2, 3]
    assert len({r["request_id"] for r in study["runs"]}) == 1
    assert study["meta"]["data_hash"] == config()["manifest_sha256"]
    assert aggregate(study["runs"], config(), "full") == study["summary"]
    for key in ("finetune", "sisa_after", "ascent"):
        decision = study["summary"][key]["decision"]
        assert decision["privacy"] == "UNINFORMATIVE"
        assert abs(decision["control"]["mean"]) < 0.03
        assert decision["verdict"] == (
            "DOES NOT MEET CRITERIA" if key == "ascent" else "INCONCLUSIVE"
        )


def test_primary_and_probes(study):
    for r in study["runs"]:
        post = r["methods"]["sisa_after"]
        fresh = r["methods"]["sisa_fresh"]
        assert post["max_probability_error"] == 0
        assert post["utility"] == fresh["utility"]
        assert post["provenance"]["earliest"] == {str(i): 0 for i in range(5)}
        assert post["work"]["examples"] == fresh["work"]["examples"] == 384621
        assert [len(p["details"]["earliest"]) for p in r["probes"]] == [1, 4, 5]
        for key, item in r["methods"].items():
            if key == item["control"]:
                assert item["deletion_s"] == 0 and item["speedup"] is None
            else:
                ref = r["methods"][item["reference"]]
                assert item["speedup"] == pytest.approx(ref["deletion_s"] / item["deletion_s"])
            for group in ("forget", "retain"):
                for attack in item["audit"][group].values():
                    assert attack["n_each"] == 2250
                    assert attack["auc"] == pytest.approx(
                        np.trapezoid(attack["roc"][1], attack["roc"][0])
                    )
                    assert attack["advantage"] == pytest.approx(
                        (attack["tp"] - attack["fp"]) / 2250
                    )
                    assert attack["balanced_accuracy"] == pytest.approx(
                        0.5 + 0.5 * attack["advantage"]
                    )


def test_paired_bounds_from_csv(study):
    with (ROOT / "results/full/metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21
    for k in ("sisa_after", "finetune", "ascent"):
        samples = [r for r in rows if r["method"] == k]
        decision = study["summary"][k]["decision"]
        for m in ("test", "forget", "auc"):
            x = np.array([float(r["delta_" + m]) for r in samples])
            half = t.ppf(0.95, 2) * x.std(ddof=1) / np.sqrt(3)
            assert decision["measures"][m]["ci90"] == pytest.approx(
                [x.mean() - half, x.mean() + half]
            )
