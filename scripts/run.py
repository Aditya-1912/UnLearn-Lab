"""Set deterministic process variables before importing the training stack."""

import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
        MPLBACKEND="Agg",
    )
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "unlearnlab.runner", *sys.argv[1:]], env=env)
    )
