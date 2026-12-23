import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def config():
    return yaml.safe_load((ROOT / "configs/config.yaml").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def read(path):
    return json.loads(path.read_bytes())


def space(path, n):
    if shutil.disk_usage(path).free < n + 32 * 1024**2:
        raise OSError(f"Insufficient storage for {n} bytes plus safety reserve")


def atomic(path, data, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting immutable file {path.name}")
        return
    space(path.parent, len(data))
    tmp = path.with_name("." + uuid.uuid4().hex)
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, obj, immutable=False):
    atomic(path, encode(obj), immutable)


def sources():
    files = [
        *sorted((ROOT / "src/unlearnlab").glob("*.py")),
        ROOT / "configs/config.yaml",
        ROOT / "docs/ANALYSIS_PLAN.md",
        ROOT / "scripts/run.py",
        ROOT / "requirements-colab.txt",
    ]
    return {p.relative_to(ROOT).as_posix(): checksum(p) for p in files}


def source_id():
    return digest(encode(sources()))


def revision():
    import subprocess

    if (ROOT / ".git").exists():
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    return os.environ.get("UNLEARN_REV", "source-archive")
