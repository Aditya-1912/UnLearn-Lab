import copy
import subprocess
import sys
import zipfile
import pytest
from unlearnlab.common import encode, checksum, config
from unlearnlab.exchange import unpack, validate, ingest
from unlearnlab.budget import estimate


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    output = tmp_path_factory.mktemp("study")
    args = [sys.executable, "scripts/run.py", "--profile", "smoke", "--output", str(output)]
    subprocess.run(args, check=True)
    path = next(output.glob("smoke/*/exports/*.zip"))
    first = validate(unpack(path))
    subprocess.run(args, check=True)
    second = validate(
        unpack(max(output.glob("smoke/*/exports/*.zip"), key=lambda f: f.stat().st_mtime_ns))
    )
    assert first["runs"] == second["runs"]
    return path


def test_roundtrip(archive, tmp_path):
    path = ingest(archive, tmp_path, checksum(archive))
    assert (path / "metrics.csv").exists() and not (path / "CLAIMS.md").exists()
    assert ingest(archive, tmp_path, checksum(archive)) == path
    (path / "evidence.json").write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Conflicting"):
        ingest(archive, tmp_path, checksum(archive))


def test_incompatible(archive):
    files = unpack(archive)
    data = validate(files)
    for key in ("seed", "request", "source", "reference", "summary", "probe"):
        changed = copy.deepcopy(data)
        run = changed["runs"][0]
        if key == "seed":
            run["seed"] = 1
        if key == "request":
            run["request_id"] = "wrong"
        if key == "reference":
            run["methods"]["ascent"]["reference"] = "sisa_fresh"
        if key == "source":
            changed["meta"]["source"] = "bad"
        if key == "summary":
            changed["summary"] = {}
        if key == "probe":
            run["probes"] = []
        with pytest.raises(ValueError):
            validate(dict(files, **{"evidence.json": encode(changed)}))


def test_unsafe(archive, tmp_path):
    with pytest.raises(ValueError):
        unpack(archive, "bad")
    for key in ("../path", "metrics.csv"):
        unsafe = tmp_path / "evil.zip"
        with zipfile.ZipFile(unsafe, "w") as z, zipfile.ZipFile(archive) as orig:
            for k in orig.namelist():
                z.writestr(k, orig.read(k) if k != key else b"invalid")
            if key.startswith(".."):
                z.writestr(key, b"")
        with pytest.raises(ValueError):
            unpack(unsafe)


def test_budget_limits():
    cfg = config()
    assert estimate(cfg, "smallcnn", 1, 0.2, 3000000, 10)["fits"]
    assert not estimate(cfg, "smallcnn", 1, 0.2, 3000000, 0.2)["fits"]
    assert not estimate(cfg, "smallcnn", 400, 100, 3000000, 10)["fits"]
