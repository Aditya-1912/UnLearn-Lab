"""Typeset the reviewed full-study edition with ReportLab 4.4.9."""

import gzip
import hashlib
import json
from pathlib import Path

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf/UnlearnLab-Study.pdf"
REVIEWED = "323237d6234f3619f4ac9f983704be651f51f5680d739ed4e1950843a85e4b38"
ink = "#102840"
body = "#263E51"
muted = "#475F73"
teal = "#007566"
blue = "#2555AB"
orange = "#AE421C"
hair = "#D3DFE5"
tint = "#E4F4F0"
white = "#FFFFFF"


def text(x, y, s, size=10, weight="Book", color=ink, right=False):
    width = pdfmetrics.stringWidth(s, weight, size)
    if x + (0 if right else width) > 577 or x - (width if right else 0) < 34:
        raise ValueError(f"Text outside the page: {s}")
    c.setFillColor(HexColor(color))
    c.setFont(weight, size)
    (c.drawRightString if right else c.drawString)(x, 792 - y, s)


def line(x, y, x2, y2, color=hair, width=0.6):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, 792 - y, x2, 792 - y2)


def box(x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, 792 - y - h, w, h, stroke=0, fill=1)


def paragraph(y, s, x=42, w=528, size=10.5, lead=15, color=body):
    for row in simpleSplit(s, "Book", size, w):
        text(x, y, row, size, "Book", color)
        y += lead
    return y


def header(n, title, subject):
    box(42, 30, 6, 14, teal)
    text(56, 42, "UNLEARNLAB", 11, "Bold")
    text(570, 42, subject, 9, "Bold", teal, True)
    line(42, 55, 570, 55)
    text(42, 93, title, 23, "Bold")
    line(42, 742, 570, 742)
    text(
        42,
        761,
        "CIFAR-10   /   SmallCNN   /   Tesla T4   /   Paired seeds 1, 2 and 3",
        8.6,
        "Book",
        muted,
    )
    text(570, 761, f"0{n}  /  02", 9, "Bold", teal, True)


def section(y, s):
    text(42, y, s, 14, "Bold")


def page_one():
    header(1, "Replay matched a full SISA rebuild", "01    /    COST AND ACCURACY")
    paragraph(
        119,
        "A random deletion of 2,250 images reached the first slice of all five shards. Replay had to start every shard from initialization. Across all three seeds, its predicted probabilities matched fresh SISA exactly, and both procedures repeated the same amount of training.",
    )
    section(192, "What the deletion cost")
    text(
        42,
        211,
        "Mean serial time per request in seconds. Bars include checkpoint work.",
        9,
        "Book",
        muted,
    )
    for x, name in [(42, "MODEL"), (202, "0 s"), (395, "70 s"), (490, "MEAN"), (570, "TEST ACC.")]:
        text(x, 237, name, 8, "Bold", muted, x > 300)
    keys = [
        ("retrain", "Single-model retrain"),
        ("sisa_fresh", "Fresh SISA"),
        ("sisa_after", "SISA replay"),
        ("finetune", "Retain fine-tuning"),
        ("ascent", "Regularized ascent"),
    ]
    for i, (k, label) in enumerate(keys):
        y = 259 + i * 26
        metric = data["summary"][k]["metrics"]
        seconds = metric["deletion_s"]["mean"]
        color = blue if i < 2 else teal
        text(42, y, label, 9.6, "Bold" if i == 2 else "Book")
        box(202, y - 8, 193, 8, "#EFF3F6")
        box(202, y - 8, 193 * seconds / 70, 8, color)
        text(490, y, f"{seconds:.2f} s", 10, "Bold", color, True)
        text(570, y, f"{metric['test']['mean']:.2%}", 10, "Book", ink, True)
    line(42, 379, 570, 379)
    paragraph(
        398,
        "The paired difference between replay and fresh SISA was +0.038 s (95% t interval -0.002 to +0.078 s). Both processed 384,621 examples over 3,042 update steps per seed.",
        size=9.6,
        lead=14,
    )
    box(42, 440, 528, 82, tint)
    text(56, 464, "A faster ensemble came with lower test accuracy", 12, "Bold", teal)
    paragraph(
        485,
        "Replay took 47.25 s versus 69.38 s for single-model retraining, but test accuracy was 22.23 percentage points lower. The original SISA ensemble already scored 59.23% before any deletion.",
        56,
        499,
        9.8,
        13.5,
    )
    section(555, "Why request location matters")
    paragraph(
        576,
        "Each timing probe started with the same unchanged ensemble. A single deleted image first touched slice three in one shard. The 100-image probe reached every first slice and left more images to replay than the primary 2,250-image request.",
        size=10,
        lead=14,
    )
    for i, (x, name) in enumerate(
        [(42, "REQUEST"), (230, "SHARDS"), (403, "EXAMPLES PROCESSED"), (570, "MEAN TIME")]
    ):
        text(x, 633, name, 8, "Bold", muted, i != 0)
    for i in range(3):
        probes = [r["probes"][i] for r in data["runs"]]
        p = probes[0]
        y = 655 + 20 * i
        line(42, y - 14, 570, y - 14)
        text(42, y, str(p["count"]) + (" image" if i == 0 else " images"), 9.5)
        text(230, y, f"{len(p['details']['earliest'])} of 5", 9.5, "Book", ink, True)
        text(403, y, f"{p['work']['examples']:,}", 9.5, "Book", ink, True)
        text(570, y, f"{sum(q['deletion_s'] for q in probes) / 3:.2f} s", 9.5, "Bold", teal, True)
    text(
        42,
        722,
        "Timing probes had no matched reference timing or privacy verdict. Sources: metrics.csv and probes.csv.",
        8.4,
        "Book",
        muted,
    )
    c.showPage()


def page_two():
    header(2, "What the evidence can establish", "02    /    PAIRED DECISIONS")
    paragraph(
        119,
        "The study compared updates with models trained without the requested images. Single-model updates used RETRAIN as their reference. Replay used fresh SISA with identical assignments. All three updates preserved test accuracy within the two-point margin against their own reference.",
    )
    section(193, "Accuracy on the deleted images")
    text(
        42,
        212,
        "Mean difference in percentage points, with paired 90% t intervals. Shading marks the allowed range.",
        9,
        "Book",
        muted,
    )

    def axis(v):
        return 160 + (v + 2.5) * 43

    box(axis(-2), 228, axis(2) - axis(-2), 93, tint)
    for v in (-2, 0, 2, 4):
        line(axis(v), 228, axis(v), 321, teal if abs(v) == 2 else hair, 1)
        text(axis(v) - 4, 336, str(v), 8.6, "Book", muted)
    for i, (k, label) in enumerate(
        [("sisa_after", "SISA replay"), ("finetune", "Fine-tuning"), ("ascent", "Reg. ascent")]
    ):
        row = data["summary"][k]["decision"]["measures"]["forget"]
        m = row["mean"] * 100
        lo, hi = [p * 100 for p in row["ci90"]]
        y = 245 + i * 30
        color = [teal, blue, orange][i]
        text(42, y + 3, label, 9.8, "Bold", color)
        line(axis(lo), y, axis(hi), y, color, 2)
        for v in (lo, hi):
            line(axis(v), y - 4, axis(v), y + 4, color, 1.2)
        c.setFillColor(HexColor(color))
        c.circle(axis(m), 792 - y, 4.2, stroke=0, fill=1)
        text(570, y + 3, f"{m:.2f}  [{lo:.2f}, {hi:.2f}]", 9.2, "Bold", ink, True)
    for i, (label, s, color) in enumerate(
        [
            (
                "SISA replay",
                "Inconclusive. The predictions matched, but the control signal was weak.",
                teal,
            ),
            (
                "Fine-tuning",
                "Inconclusive. The interval crossed the upper limit of +2 points.",
                blue,
            ),
            ("Reg. ascent", "Failed. The entire interval exceeded the upper limit.", orange),
        ]
    ):
        text(42, 365 + i * 21, label, 9.5, "Bold", color)
        text(149, 365 + i * 21, s, 9.3, "Book", ink)
    section(445, "The membership audit had a weak control signal")
    paragraph(
        467,
        "An observer compared negative loss on 2,250 requested images with 2,250 unseen images matched by class. The unchanged control had to differ from its reference by at least 0.03 AUC, with a 95% interval excluding zero. Both gaps excluded zero but missed the size requirement.",
        size=10,
        lead=14,
    )
    for i, (name, key) in enumerate(
        [("Original vs RETRAIN", "finetune"), ("SISA before vs fresh SISA", "sisa_after")]
    ):
        d = data["summary"][key]["decision"]["control"]
        y = 537 + 24 * i
        line(42, y - 16, 570, y - 16)
        text(42, y, name, 9.6, "Bold")
        text(
            570,
            y,
            f"Gap {d['mean']:+.4f} AUC     95% interval [{d['ci95'][0]:.4f}, {d['ci95'][1]:.4f}]",
            9.4,
            "Book",
            ink,
            True,
        )
    paragraph(
        591,
        "No method earned a positive forgetting verdict. A near-chance attack cannot establish erasure. Only one deletion request was evaluated, so the intervals describe differences across training seeds conditional on that request.",
        size=10.4,
        lead=15,
    )
    text(42, 660, "EVIDENCE    /    results/full", 9, "Bold", teal)
    text(
        42,
        678,
        "See AUDIT.md for seed-level results and docs/ANALYSIS_PLAN.md for the prospective decision rules.",
        8.5,
        "Book",
        muted,
    )
    for i, r in enumerate(data["runs"]):
        text(42, 695 + i * 14, f"Seed {r['seed']}     {r['run_id']}", 8.4, "Book", muted)
    c.showPage()


if __name__ == "__main__":
    raw = gzip.decompress((ROOT / "results/full/evidence.json.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != REVIEWED:
        raise ValueError(
            "Re-review conclusions against changed evidence before releasing a new edition."
        )
    data = json.loads(raw)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    for name, face in (("Book", "Vera.ttf"), ("Bold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / face)))
    c = Canvas(str(OUT), pagesize=(612, 792), invariant=True)
    c.setTitle("UnlearnLab | CIFAR-10 deletion study")
    c.setAuthor("UnlearnLab")
    page_one()
    page_two()
    c.save()
