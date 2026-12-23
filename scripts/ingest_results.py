import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unlearnlab.exchange import ingest
from unlearnlab.common import ROOT, read, atomic


def update_readme(folder):
    """Change only the maintained results block in the default checkout."""
    if folder.resolve() != (ROOT / "results/full").resolve():
        return
    path = ROOT / "README.md"
    if not path.exists():
        return
    before, start, rest = path.read_text().partition("<!-- BEGIN VERIFIED STUDY -->")
    _, end, after = rest.partition("<!-- END VERIFIED STUDY -->")
    if not start or not end:
        return
    data = read(folder / "evidence.json")
    lines = [
        "",
        "Validated CIFAR-10 comparisons across three paired seeds. Brackets show 95% t intervals.",
        "",
        "| Update | Δ held-out accuracy | Δ forgetting AUC | Deletion s | Decision |",
        "|---|---|---|---|---|",
    ]
    for name in ("sisa_after", "finetune", "ascent"):
        row = data["summary"][name]
        values = []
        for key in ("delta_test", "delta_auc", "deletion_s"):
            m = row["metrics"][key]
            lo, hi = m["ci95"]
            values.append(f"{m['mean']:.4f} [{lo:.4f}, {hi:.4f}]")
        lines.append("| " + " | ".join([name, *values, row["decision"]["verdict"]]) + " |")
    lines += [
        "",
        "[Run IDs, references, control checks and limitations](results/full/AUDIT.md) · [Validated claims](results/full/CLAIMS.md)",
        "",
    ]
    atomic(path, (before + start + "\n".join(lines) + end + after).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", help="Defaults to the adjacent .sha256 file")
    p.add_argument("--dest", type=Path, default=ROOT / "results")
    a = p.parse_args()
    sha = a.sha256 or a.archive.with_suffix(".sha256").read_text().split()[0]
    imported = ingest(a.archive, a.dest, sha)
    update_readme(imported)
    print("Accepted", imported)
