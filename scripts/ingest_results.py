import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from unlearnlab.exchange import ingest
from unlearnlab.common import ROOT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--sha256", help="Defaults to the adjacent .sha256 file")
    p.add_argument("--dest", type=Path, default=ROOT / "results")
    a = p.parse_args()
    sha = a.sha256 or a.archive.with_suffix(".sha256").read_text().split()[0]
    print("Accepted", ingest(a.archive, a.dest, sha))
