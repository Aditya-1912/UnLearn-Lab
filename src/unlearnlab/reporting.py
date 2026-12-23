"""Compute descriptive and paired evidence. Render from records only."""

import itertools
import numpy as np
from .common import atomic, save
from .metrics import REFERENCES, CONTROLS, js
from .statistics import summary, decide


def flatten(results):
    rows = []
    for run in results:
        for k, r in run["methods"].items():
            fields = dict(
                seed=run["seed"],
                run_id=run["run_id"],
                method=k,
                reference=r["reference"],
                **{key: r["utility"][key] for key in ("retain", "forget", "test", "gap")},
                **{"delta_" + key: v for key, v in r["delta"].items()},
                **{"js_" + key: v for key, v in r["js"].items()},
                **{
                    f"{g}_{s}_{m}": a[m]
                    for g in ("forget", "retain")
                    for s, a in r["audit"][g].items()
                    for m in ("auc", "balanced_accuracy", "advantage")
                },
                deletion_s=r["deletion_s"],
                speedup=r["speedup"],
                ms_per_image=r["ms_per_image"],
                audit_s=r["audit_s"],
                **{key: v for key, v in r["work"].items() if key != "learning_rates"},
            )
            rows.append(fields)
    return rows


def aggregate(results, cfg, profile):
    rows = flatten(results)
    stats = {}
    for k in sorted({row["method"] for row in rows}):
        series = [r for r in rows if r["method"] == k]
        item = {
            "metrics": {
                m: summary([r[m] for r in series])
                for m in series[0]
                if m not in {"seed", "run_id", "method", "reference"}
            }
        }
        if profile == "full" and k not in ("retrain", "sisa_fresh"):
            item["decision"] = decide(
                [r["methods"][k]["delta"] for r in results],
                [r["methods"][CONTROLS[k]]["delta"]["auc"] for r in results],
                cfg["margins"],
            )
        stats[k] = item
    return stats


def variation(root, results, n):
    pairs = []
    for a, b in itertools.combinations(results, 2):
        for key in ("retrain", "sisa_fresh"):
            if key not in a["methods"] or key not in b["methods"]:
                continue
            x, y = [
                np.load(root / f"seed{row['seed']}" / f"{key}.npy", allow_pickle=False)
                for row in (a, b)
            ]
            pairs.append(
                dict(
                    reference=key,
                    seeds=[a["seed"], b["seed"]],
                    forget=js(x[:n], y[:n]),
                    test=js(x[n:], y[n:]),
                )
            )
    return pairs


def fmt(v):
    if v is None:
        return "N/A"
    return f"{v:.5g}"


def markdown(data):
    profile = data["meta"]["profile"]
    label = {
        "smoke": "Synthetic software validation only. No empirical claims.",
        "quick": "Preliminary validation diagnostic only. The test column refers to held-out validation.",
        "full": "CIFAR-10, conditional on a single fixed request.",
    }[profile]
    lines = [
        f"# UnlearnLab audit · {profile}",
        "",
        label,
        "",
        "Model **" + data["resolved"]["architecture"] + "**. Request **" + data["scenario"] + "**.",
        "",
        "Run IDs " + ", ".join(r["run_id"] for r in data["runs"]),
        "",
    ]
    for run in data["runs"]:
        lines += [f"## Seed {run['seed']}", "", "Request digest `" + run["request_id"] + "`", ""]
        if run["methods"]:
            lines += [
                "| Method | Reference | Retain | Forget | Test | Forget AUC | Δ AUC | JS forget | Deletion s |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        for k, r in run["methods"].items():
            u = r["utility"]
            vals = [
                u["retain"],
                u["forget"],
                u["test"],
                r["audit"]["forget"]["negative_loss"]["auc"],
                r["delta"]["auc"],
                r["js"]["forget"],
                r["deletion_s"],
            ]
            lines.append(
                "| " + k + " | " + r["reference"] + " | " + " | ".join(map(fmt, vals)) + " |"
            )
        lines += [""]
        for p in run["probes"]:
            lines.append(
                f"- {p['count']} deletions took {fmt(p['deletion_s'])} s across {len(p['details']['earliest'])} shards. {p['work']['examples']} examples processed."
            )
    if data["summary"]:
        lines += [
            "",
            "## Between-seed estimates",
            "",
            "Values show mean and 95% t interval. N/A indicates insufficient seeds or an undefined ratio.",
            "",
            "| Method | n | Δ forget | Δ test | Δ AUC | Decision | Privacy |",
            "|---|---:|---|---|---|---|---|",
        ]
    for k, s in data["summary"].items():

        def interval(key):
            v = s["metrics"][key]
            return (
                fmt(v["mean"])
                + " ["
                + (", ".join(map(fmt, v["ci95"])) if v["ci95"] else "N/A")
                + "]"
            )

        d = s.get("decision", {})
        lines.append(
            f"| {k} | {s['metrics']['test']['n']} | "
            + " | ".join(interval("delta_" + m) for m in ("forget", "test", "auc"))
            + " | "
            + d.get("verdict", "N/A")
            + " | "
            + d.get("privacy", "N/A")
            + " |"
        )
    if data["variation"]:
        lines += [
            "",
            "## Variation across reference seeds",
            "",
            "These pairs share models. Values are descriptive JS divergences in nats.",
            "",
        ]
        for pair in data["variation"]:
            lines.append(
                f"- {pair['reference']} seeds {pair['seeds']} · forget {fmt(pair['forget'])} · test {fmt(pair['test'])}"
            )
    if profile == "full" and data["summary"]:
        lines += [
            "",
            "## Equivalence checks",
            "",
            "| Method | Forget 90% | Test lower 95% | AUC 90% | Control AUC gap 95% | Mean failures | Interval failures |",
            "|---|---|---:|---|---|---|---|",
        ]
        for k, s in data["summary"].items():
            if "decision" not in s:
                continue
            d = s["decision"]
            m = d["measures"]

            def bounds(value):
                return " to ".join(map(fmt, value)) if value else "N/A"

            lines.append(
                "| "
                + " | ".join(
                    [
                        k,
                        bounds(m["forget"]["ci90"]),
                        fmt(m["test"]["lower95"]),
                        bounds(m["auc"]["ci90"]),
                        bounds(d["control"]["ci95"]),
                        ", ".join(d["mean_violations"]) or "None",
                        ", ".join(d["interval_violations"]) or "None",
                    ]
                )
                + " |"
            )
    for run in data["runs"]:
        if "sisa_after" in run["methods"]:
            sisa = run["methods"]["sisa_after"]
            lines += [
                "",
                f"Seed {run['seed']} SISA replay absolute error {fmt(sisa['max_probability_error'])}. Agreement within tolerance {sisa['agreement']}. "
                f"Against single-model RETRAIN, held-out change {fmt(sisa['vs_retrain']['test'])} and measured speedup {fmt(sisa['vs_retrain_speedup'])}×.",
            ]
    if "budget" in data:
        lines += [
            "",
            "## Pilot estimates",
            "",
            "| Architecture | Epoch s | Shard s | GPU hours | Storage GiB | Fits |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for r in data["budget"]:
            lines.append(
                "| "
                + r["architecture"]
                + " | "
                + " | ".join(fmt(r.get(k)) for k in ("epoch_s", "shard_s", "hours", "storage_gib"))
                + " | "
                + str(r["fits"])
                + " |"
            )
            if r.get("reason"):
                lines.append("")
                lines.append(r["reason"])
    lines += [
        "",
        "## Interpretation",
        "",
        "Higher negative loss predicts membership. Below-chance AUC may mean reversed leakage. A weak control cannot certify forgetting. Reference variation pairs are dependent. Read individual intervals and raw counts in evidence.json. Memory is unavailable on CPU and zero-time controls have no speedup. The benchmark retains historical checkpoints and makes no compliance or erasure guarantee.",
    ]
    return "\n".join(lines) + "\n"


def render(dest, data):
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "evidence.json", data)
    atomic(dest / "AUDIT.md", markdown(data).encode())
    rows = flatten(data["runs"])
    probes = [
        dict(
            seed=r["seed"],
            run_id=r["run_id"],
            count=p["count"],
            seconds=p["deletion_s"],
            examples=p["work"]["examples"],
            earliest=p["details"]["earliest"],
        )
        for r in data["runs"]
        for p in r["probes"]
    ]
    for key, items in (("metrics", rows), ("probes", probes)):
        if items:
            pd.DataFrame(items).to_csv(dest / (key + ".csv"), index=False, na_rep="N/A")
    if rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        frame = pd.DataFrame(rows)
        for ax, (field, title) in zip(
            axes,
            [
                ("test", "Held-out accuracy"),
                ("forget_negative_loss_auc", "Forgetting AUC"),
                ("deletion_s", "Deletion seconds"),
            ],
        ):
            for seed, group in frame.groupby("seed"):
                ax.scatter(group.method, group[field], label=f"Seed {seed}", s=45)
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=55)
            ax.grid(axis="y", alpha=0.25)
        axes[-1].legend()
        fig.suptitle(
            "UnlearnLab / " + data["meta"]["profile"] + " / " + data["resolved"]["architecture"]
        )
        fig.savefig(dest / "comparison.png", dpi=140)
        plt.close(fig)
        fig, axes = plt.subplots(
            1,
            len(data["runs"]),
            squeeze=False,
            figsize=(5 * len(data["runs"]), 4.5),
            layout="constrained",
        )
        for ax, run in zip(axes[0], data["runs"]):
            ax.plot([0, 1], [0, 1], ":", color="#999999")
            for k, item in run["methods"].items():
                x, y = item["audit"]["forget"]["negative_loss"]["roc"]
                ax.plot(x, y, drawstyle="steps-post", label=k, alpha=0.8)
            ax.set(
                xlabel="False positive rate",
                ylabel="True positive rate",
                title=f"Seed {run['seed']}",
            )
        axes[0, -1].legend(fontsize=8)
        fig.suptitle("Forgetting ROC · negative loss · " + data["meta"]["profile"])
        fig.savefig(dest / "roc.png", dpi=135)
        plt.close(fig)


def publish(root, meta, cfg, resolved, results, method, scenario):
    from .exchange import pack

    complete = (
        method == "all"
        and scenario == "all"
        and [r["seed"] for r in results] == cfg["seeds"][meta["profile"]]
        and all(set(r["methods"]) == set(REFERENCES) and len(r["probes"]) == 3 for r in results)
    )
    data = dict(
        meta=meta,
        resolved=resolved,
        runs=results,
        method=method,
        scenario=scenario,
        summary=aggregate(results, cfg, meta["profile"]),
        variation=variation(root, results, 15 if meta["profile"] == "smoke" else 2250),
    )
    dest = (
        root
        / "reports"
        / (method + "-" + scenario + "-" + "".join(str(x["seed"]) for x in results))
    )
    if meta["profile"] == "full":
        from .common import read

        data["budget"] = read(root / "budget.json")
    render(dest, data)
    if complete:
        pack(root, dest, data)
    else:
        print("SKIPPED complete export | requested subset or pending seeds")
    print("Report", dest)
