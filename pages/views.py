import gzip
import hashlib
import html
import json
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

PAGES = ["Home", "Deletion Request", "Method Comparison", "MIA Audit", "Experiments", "About"]
METHODS = {"sisa_after": "SISA replay", "finetune": "Fine-tuning", "ascent": "Regularized ascent"}
NAMES = {
    **METHODS,
    "original": "Original · No-Op",
    "retrain": "Retrain",
    "sisa_fresh": "Fresh SISA",
    "sisa_before": "SISA before",
}
PROFILE = {
    "smoke": "Smoke · Synthetic",
    "quick": "Quick · Pilot",
    "full": "Full · CIFAR-10",
}
BLUE = "#76adff"
TEAL = "#49d8bf"


def label(text):
    st.html(f'<div class="overline">{html.escape(text)}</div>')


def number(v):
    return "N/A" if v is None else f"{v:.4f}"


def metrics(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value, border=True)


def matrix(earliest):
    cells = "<span></span>" + "".join(f"<span>Slice {i + 1}</span>" for i in range(5))
    for sh in range(5):
        first = earliest.get(str(sh), 5)
        cells += f"<span>Shard {sh + 1}</span>"
        for sl in range(5):
            replay = sl >= first
            cells += f'<div class="{"replay" if replay else "keep"}">{"↻" if replay else "–"}</div>'
    st.html('<div class="matrix">' + cells + "</div>")
    st.caption(
        "↻ Replay from the first affected slice   ·   – Reuse checkpoint   ·   Display numbering starts at one"
    )


def chart(rows):
    frame = pd.DataFrame(rows)
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, size=17)
        .encode(
            x=alt.X("Seconds:Q", title="Deletion time in seconds", axis=alt.Axis(gridOpacity=0.15)),
            y=alt.Y("Method:N", sort=None, title=None, axis=alt.Axis(labelLimit=180)),
            color=alt.Color(
                "Group:N",
                scale=alt.Scale(
                    domain=["Update", "Reference", "Control"], range=[TEAL, BLUE, "#9cacc5"]
                ),
            ),
            tooltip=["Method", "Seconds"],
        )
    )
    st.altair_chart(bars.properties(height=225), use_container_width=True)


def home(data, run):
    records = run["methods"]
    post = records["sisa_after"]
    st.title("Deletion audit")
    if data["meta"]["profile"] == "full":
        st.write(
            f"**CIFAR-10** · 2,250 deleted images · 5% of training data · {data['meta']['environment']['hardware']}"
        )
        if all(data["summary"][k]["decision"]["privacy"] == "UNINFORMATIVE" for k in METHODS):
            st.info("Both control gaps fell below 0.03 AUC. The audit cannot establish forgetting.")
    else:
        st.write(
            "How closely does a model after deletion match one trained without the requested examples?"
        )
    metrics(
        [
            ("Recorded methods", str(len(records))),
            ("Training seeds", str(len(data["runs"]))),
            ("SISA shards affected", f"{len(post['provenance']['earliest'])} / 5"),
            ("Replay agreement", "Within tolerance" if post["agreement"] else "Mismatch"),
        ]
    )
    if data["meta"]["profile"] == "full":
        with st.container(border=True):
            label("Paired results   /   All three seeds")
            rows = []
            for k in ("sisa_after", "sisa_fresh", "finetune", "ascent", "retrain"):
                summary = data["summary"][k]
                m = summary["metrics"]
                rows.append(
                    {
                        "Method": NAMES[k],
                        "Test accuracy": f"{m['test']['mean']:.2%}",
                        "Deletion": f"{m['deletion_s']['mean']:.2f} s",
                        "Δ forget": f"{100 * m['delta_forget']['mean']:+.2f} pp"
                        if k in METHODS
                        else "Reference",
                        "Verdict": summary.get("decision", {})
                        .get("verdict", "Reference")
                        .capitalize(),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "Mean differences use fresh SISA for replay and RETRAIN for both single-model updates. "
                "See Method Comparison for uncertainty. Charts below use the selected seed."
            )
    left, right = st.columns([1.05, 1], gap="medium")
    with left.container(border=True):
        label("01   /   Efficiency")
        st.subheader("Deletion time")
        fields = []
        for k in (
            "sisa_after",
            "sisa_fresh",
            "finetune",
            "ascent",
            "retrain",
            "original",
            "sisa_before",
        ):
            r = records[k]
            fields.append(
                {
                    "Method": NAMES[k],
                    "Seconds": r["deletion_s"],
                    "Group": "Update"
                    if k in METHODS
                    else "Reference"
                    if k == r["reference"]
                    else "Control",
                }
            )
        chart(fields)
        st.caption("Controls make zero updates. Training and audit costs are reported separately.")
    with right.container(border=True):
        label("02   /   SISA")
        st.subheader("Replay boundaries")
        matrix(post["provenance"]["earliest"])
        st.write(
            f"Maximum probability error against fresh SISA is **{post['max_probability_error']:.3g}**."
        )
        st.caption("Tolerance 0.000001. Agreement is specific to this training procedure.")


def request(run):
    st.title("Deletion request")
    selected = st.selectbox(
        "Recorded request",
        ["Primary" if run["request"] == "random5" else "Development"]
        + [f"Timing only · {p['count']} examples" for p in run["probes"]],
    )
    if selected.startswith("Timing"):
        p = next(p for p in run["probes"] if selected == f"Timing only · {p['count']} examples")
        st.write("Timing only. Each probe starts from the same unchanged ensemble.")
        detail = p["details"]
        work = p["work"]
        duration = p["deletion_s"]
        rid = p["request_id"]
    else:
        p = run["methods"]["sisa_after"]
        detail = p["provenance"]
        work = p["work"]
        duration = p["deletion_s"]
        rid = run["request_id"]
        st.write(
            "The fixed 5% request is shared across methods. All values come from saved experiments."
        )
    metrics(
        [
            ("Affected shards", len(detail["earliest"])),
            ("Deletion seconds", number(duration)),
            ("Examples processed", work["examples"]),
            ("Update steps", work["steps"]),
        ]
    )
    with st.container(border=True):
        st.subheader("Shard replay")
        matrix(detail["earliest"])
    st.caption("Request SHA-256 · " + rid)


def trio(run, key):
    row = run["methods"][key]
    return [(k, run["methods"][k]) for k in (row["control"], key, row["reference"])]


def choose():
    return st.selectbox("Deletion method", list(METHODS), format_func=METHODS.get)


def comparison(data, run):
    st.title("Method comparison")
    key = choose()
    rows = []
    for k, r in trio(run, key):
        u = r["utility"]
        rows.append(
            {
                "Model": NAMES[k],
                "Retain": u["retain"],
                "Forget": u["forget"],
                "Held-out": u["test"],
                "JS forget": r["js"]["forget"],
                "JS held-out": r["js"]["test"],
                "Deletion s": r["deletion_s"],
                "Speedup": number(r["speedup"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Accuracy is a fraction. Jensen–Shannon divergence is in nats. Speedup uses the matched reference. N/A denotes zero update time."
    )
    row = run["methods"][key]
    if row["over_forgetting"]:
        st.warning(
            "Forget accuracy is more than two percentage points below the matched reference."
        )
    if key == "sisa_after":
        st.write(
            f"Against single-model RETRAIN, the held-out change is {row['vs_retrain']['test']:+.2%} and measured speedup is {row['vs_retrain_speedup']:.2f}×."
        )
    s = data["summary"][key]
    st.subheader("Paired differences across seeds")
    values = []
    for name in ("forget", "test", "auc"):
        stat = s["metrics"]["delta_" + name]
        ci = stat["ci95"]
        values.append(
            {
                "Measure": {
                    "forget": "Forget accuracy",
                    "test": "Held-out accuracy",
                    "auc": "Forgetting AUC",
                }[name],
                "n": stat["n"],
                "Mean": number(stat["mean"]),
                "SD": number(stat["sd"]),
                "95% t interval": " to ".join(map(number, ci)) if ci else "N/A · one seed",
            }
        )
    st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch")
    if "decision" in s:
        d = s["decision"]
        st.write(f"**{d['verdict']}** · Privacy audit {d['privacy']}")
        lo, hi = d["measures"]["forget"]["ci90"]
        st.caption(
            f"Forget accuracy difference, paired 90% interval [{100 * lo:+.2f}, {100 * hi:+.2f}] percentage points. "
            "The acceptable range is −2 to +2. A positive verdict also requires an informative control."
        )
        with st.expander("Decision bounds and violations"):
            st.json(d)
    else:
        st.caption("Empirical decisions require the full study.")
    with st.expander("Held-out accuracy by class"):
        st.dataframe(
            pd.DataFrame(
                {NAMES[k]: r["utility"]["per_class"] for k, r in trio(run, key)},
                index=[
                    "Airplane",
                    "Car",
                    "Bird",
                    "Cat",
                    "Deer",
                    "Dog",
                    "Frog",
                    "Horse",
                    "Ship",
                    "Truck",
                ]
                if data["meta"]["profile"] != "smoke"
                else range(10),
            ),
            width="stretch",
        )


def mia(data, run):
    st.title("Membership inference audit")
    a, b, c = st.columns(3)
    with a:
        key = choose()
    group = b.selectbox(
        "Audit",
        ["forget", "retain"],
        format_func=lambda k: {"forget": "Deleted vs unseen", "retain": "Retained vs unseen"}[k],
    )
    score = c.selectbox(
        "Membership score",
        ["negative_loss", "negative_entropy", "confidence"],
        format_func=lambda k: k.replace("_", " ").title(),
    )
    table = []
    curves = []
    for k, r in trio(run, key):
        v = r["audit"][group][score]
        table.append(
            {
                "Model": NAMES[k],
                "AUC": v["auc"],
                "Balanced accuracy": v["balanced_accuracy"],
                "Advantage": v["advantage"],
                "Each group": v["n_each"],
                "Δ AUC · bootstrap 95%": " to ".join(map(number, v["paired_bootstrap95"])),
            }
        )
        curves.extend(
            {"FPR": x, "TPR": y, "Model": NAMES[k], "Index": i}
            for i, (x, y) in enumerate(zip(*v["roc"]))
        )
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(
        "Bootstrap intervals reflect example sampling within this seed. The unchanged control sets the threshold on separate calibration IDs."
    )
    left, right = st.columns([3, 2])
    with left:
        base = (
            alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]}))
            .mark_line(strokeDash=[4, 5], color="#718298")
            .encode(x="FPR", y="TPR")
        )
        lines = (
            alt.Chart(alt.InlineData(values=curves))
            .mark_line()
            .encode(
                x=alt.X("FPR:Q", title="False positive rate"),
                y=alt.Y("TPR:Q", title="True positive rate"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(range=[BLUE, TEAL, "#f2b774"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                order="Index:Q",
            )
        )
        st.altair_chart((base + lines).properties(height=300), use_container_width=True)
    with right:
        v = run["methods"][key]["audit"][group][score]
        st.subheader("Low false positive rates")
        for f in ("1", "5", "10"):
            p = v["low_fpr"][f]
            st.write(f"**{f}% FPR** · TPR {number(p['tpr'])} · {p['expected_fp']:.2f} expected FP")
        st.caption("N/A below ten expected false positives.")
        st.write(
            "AUC below 0.5 may reveal reversed leakage. Weak attacks cannot certify forgetting."
        )
        d = data["summary"][key].get("decision")
        if d:
            st.write("Primary control check · " + d["privacy"])
            st.caption(
                f"Across seeds, the unchanged control minus reference gap is {d['control']['mean']:+.4f} AUC. The required absolute gap is 0.03."
            )


def experiments(data, run, path):
    st.title("Experiments")
    st.write("Saved seeds and immutable request IDs")
    st.dataframe(
        pd.DataFrame(
            [
                {"Seed": r["seed"], "Run ID": r["run_id"], "Request": r["request_id"]}
                for r in data["runs"]
            ]
        ),
        hide_index=True,
    )
    st.download_button(
        "Download metrics CSV", (path / "metrics.csv").read_bytes(), "metrics.csv", "text/csv"
    )
    st.subheader("Resource use")
    rows = []
    for k, r in run["methods"].items():
        w = r["work"]
        rows.append(
            dict(
                model=NAMES[k],
                setup_s=w["setup_s"],
                training_s=w["training_s"],
                checkpoint_s=w["checkpoint_s"],
                audit_s=r["audit_s"],
                ms_per_image=r["ms_per_image"],
                peak_gpu_bytes=number(w["peak_gpu_bytes"]),
                bytes_written=w["bytes_written"],
                steps=w["steps"],
            )
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Peak GPU memory is N/A on CPU. Training includes the cost of preparing controls.")
    with st.expander("Recipe, runtime and reference variation"):
        st.json({k: data[k] for k in ("resolved", "meta", "variation")})


def about():
    st.title("About UnlearnLab")
    st.write(
        "A research benchmark for checking the behavior of image classifiers after a deletion request."
    )
    st.markdown("""### Two references

**Single models** use fresh training on retained examples. Fine-tuning and regularized gradient ascent start from independent copies of the original model.

**SISA** averages five shard models. Replay restores the boundary immediately before the earliest affected slice in each shard. Its reference rebuilds all shards with the original assignments and deleted examples excluded.

### What the evidence can establish

An observer with probabilities and true labels can look for membership signals. Distinguishability can reveal a problem. Weak attacks and similar predictions cannot prove erasure or legal compliance. The study keeps pre-deletion checkpoints for reproducibility.

The app reads accepted files only. It cannot train a model or execute a new deletion request.""")
    st.link_button("Read the SISA paper", "https://arxiv.org/abs/1912.03817")


def load_verified(path, profile):
    packed = path / "evidence.json.gz"
    raw = (
        gzip.decompress(packed.read_bytes())
        if packed.exists()
        else (path / "evidence.json").read_bytes()
    )
    provenance = json.loads((path / "provenance.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != provenance["evidence_sha256"]:
        raise ValueError("Changed evidence")
    data = json.loads(raw)
    if (
        data["meta"]["profile"] != profile
        or data["meta"]["source"] != provenance["source"]
        or [r["run_id"] for r in data["runs"]] != provenance["runs"]
    ):
        raise ValueError("Mismatched profile or provenance")
    return data


def render(root: Path):
    st.html((Path(__file__).parent / "theme.html").read_text())
    with st.sidebar:
        st.html('<div class="wordmark"><b>U</b> Unlearn<span>Lab</span></div>')
        label("Research workspace")
        page = st.radio("Explore", PAGES, label_visibility="collapsed")
        st.divider()
        options = [
            k
            for k in PROFILE
            if all((root / k / f).is_file() for f in ("AUDIT.md", "metrics.csv", "provenance.json"))
            and any((root / k / f).is_file() for f in ("evidence.json", "evidence.json.gz"))
        ][::-1]
        if not options:
            st.info("No accepted runs")
        else:
            profile = st.selectbox("Evidence", options, format_func=PROFILE.get)
            path = root / profile
            try:
                data = load_verified(path, profile)
                seeds = [r["seed"] for r in data["runs"]]
                seed = st.selectbox("Training seed", seeds)
                run = next(r for r in data["runs"] if r["seed"] == seed)
            except (ValueError, KeyError, TypeError, OSError, EOFError, StopIteration):
                st.error("Invalid evidence. Reimport a verified archive.")
                return
            st.download_button(
                "Download audit ↓",
                (path / "AUDIT.md").read_bytes(),
                "UnlearnLab-audit.md",
                "text/markdown",
                width="stretch",
            )
    if page == "About":
        about()
        return
    if not options:
        st.title("Results unavailable")
        st.write("Import a validated results archive to explore recorded comparisons.")
        st.code("python scripts/ingest_results.py path/to/results.zip")
        return
    label(f"UnlearnLab     /     {page}     ·     {data['resolved']['architecture']}")
    if profile == "smoke":
        st.info(
            "Synthetic smoke run · Software validation only. CIFAR-10 study pending."
            if "full" not in options
            else "Synthetic smoke run · Software validation only."
        )
    if profile == "quick":
        st.warning("Preliminary development run · All held-out results use validation data.")
    if page == "Home":
        home(data, run)
    elif page == "Deletion Request":
        request(run)
    elif page == "Method Comparison":
        comparison(data, run)
    elif page == "MIA Audit":
        mia(data, run)
    else:
        experiments(data, run, path)
    st.caption(f"Run {run['run_id']}  ·  {run['evaluation_split']}  ·  seed {seed}")
