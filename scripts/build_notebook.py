"""Generate a Colab notebook with exact, deterministic, allowlisted study sources."""

import base64
import io
import json
from pathlib import Path
import sys
import zipfile
import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from unlearnlab.common import digest, sources, source_id, revision  # noqa: E402

TARGET = ROOT / "notebooks/UnlearnLab_Complete.ipynb"


def bundle():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in sources():
            z.writestr(
                zipfile.ZipInfo(name),
                (ROOT / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return buf.getvalue()


def notebook():
    cells = []

    def add(text, code=False):
        cell = (nb.v4.new_code_cell if code else nb.v4.new_markdown_cell)(text.strip())
        cell["id"] = f"unlearnlab-{len(cells):02d}"
        cells.append(cell)

    add("""# UnlearnLab  /  Reproduce the deletion audit

How closely do deletion updates match training without the data? Compare utility, timing and membership scores against matched references. Run all cells on a free GPU. **Full** uses the fixed CIFAR-10 request and paired seeds 1–3. **Quick** is a preliminary development diagnostic. **Smoke** uses synthetic data only. No GPU or insufficient budget leaves full evidence pending.

You will be asked to authorize Drive on Colab. This notebook keeps historical model checkpoints for recovery. No code edits, access tokens or repository clone are needed. The final cell locates a compact result ZIP and its checksum.""")
    add(
        """#@title 1 · Select a profile
PROFILE = "full" #@param ["full", "quick", "smoke"]
import os, sys, platform, shutil, subprocess, base64, io, zipfile, hashlib, json
from pathlib import Path
assert PROFILE in {"full","quick","smoke"}
colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
kaggle = Path("/kaggle/working").exists()
work = Path("/content") if colab else Path("/kaggle/working") if kaggle else Path.cwd()
print("Python", platform.python_version(), "free GiB", round(shutil.disk_usage(work).free/2**30,1))
""",
        True,
    )
    packed = bundle()
    add(
        "## 2 · Verify and install\\n\\nThe embedded archive contains only research modules, configuration, the launcher, the analysis plan and the Colab dependency list. The preinstalled CUDA PyTorch pair stays in place.".replace(
            "\\n", "\n"
        )
    )
    add(
        f'''#@title Check the source archive and every member
PAYLOAD = "{base64.b64encode(packed).decode()}"
EXPECTED = {sources()!r}
BUNDLE_ID = "{source_id()}"
os.environ["UNLEARN_REV"] = "{revision()}"
raw = base64.b64decode(PAYLOAD,validate=True)
assert hashlib.sha256(raw).hexdigest() == "{digest(packed)}"
source = work / ("UnlearnLab-source-" + BUNDLE_ID[:12])
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    assert sorted(z.namelist()) == sorted(EXPECTED)
    for name, sha in EXPECTED.items():
        body = z.read(name)
        assert hashlib.sha256(body).hexdigest() == sha
        dest = source / name
        assert dest.resolve().is_relative_to(source.resolve())
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(body)
print("Verified",len(EXPECTED),"files",BUNDLE_ID)
''',
        True,
    )
    add(
        '''#@title Prepare the research environment in a subprocess
if colab or kaggle:
    subprocess.run([sys.executable,"-m","pip","install","-q","-r",str(source/"requirements-colab.txt")],check=True)
probe = """import torch, torchvision
print(torch.__version__,torchvision.__version__)
print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')
print(int(torch.cuda.is_available()))"""
info = subprocess.check_output([sys.executable,"-c",probe],text=True)
print(info)
gpu = info.strip().endswith("1")
if not gpu:
    print("BLOCKED | GPU profiles pending. Running synthetic validation only.")
''',
        True,
    )
    add("""## 3 · Persistent runs and local cache

Only approve the Drive prompt if you want to use MyDrive/UnlearnLab. On Kaggle attach the verified CIFAR Python archive as input or enable network access. Save a private output version before leaving. For recovery restore the previous runs directory under the working directory.""")
    add(
        """#@title Configure storage
store = work/"UnlearnLab"
if colab:
    from google.colab import drive
    drive.mount("/content/drive")
    store = Path("/content/drive/MyDrive/UnlearnLab")
cache = work/"UnlearnLab-data"
cache.mkdir(exist_ok=True)
if kaggle:
    incoming = Path("/kaggle/input")
    tar = next(incoming.rglob("cifar-10-python.tar.gz"),None)
    if tar and not (cache/tar.name).exists():
        shutil.copyfile(tar,cache/tar.name)
    previous = next(incoming.glob("*/UnlearnLab/runs"),None)
    if previous and not (store/"runs").exists():
        shutil.copytree(previous,store/"runs")
runs = store/"runs"
runs.mkdir(exist_ok=True,parents=True)
print("Persistent root",store,"free GiB",round(shutil.disk_usage(store).free/2**30,2))
""",
        True,
    )
    add("""## 4 · Data and smoke gate

The launcher checks the archive, counts, immutable split and request IDs. Repeating Run All reuses compatible verified states. Any failed command stops execution.""")
    add(
        """#@title Check data and the full software path
def launch(profile,*extra):
    cmd = [sys.executable,str(source/"scripts/run.py"),"--profile",profile,
           "--data",str(cache),"--output",str(runs),*extra]
    env = dict(os.environ,PYTHONUNBUFFERED="1")
    with subprocess.Popen(cmd,cwd=source,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True) as proc:
        lines=[]
        for line in proc.stdout:
            print(line,end="")
            lines.append(line.strip())
    if proc.returncode:
        raise RuntimeError(f"FAIL | {profile} | see the run journal above")
    return lines

if PROFILE != "smoke" and gpu:
    launch(PROFILE,"--prepare-only")
lines = launch("smoke")
actual = "smoke"
""",
        True,
    )
    add("""## 5 · Budget, freeze and evaluate

Full times both architectures and shard work, checks time and storage, tunes only with seed 0, and writes budget.json and resolved.json before evaluation. Each paired seed trains or restores references, SISA, probes and updates, then runs both audits. A blocked budget leaves only smoke evidence. Keep the same profile and GPU type when resuming.""")
    add(
        """#@title Run the requested study
if PROFILE != "smoke" and gpu:
    lines = launch(PROFILE)
    if not any(line.startswith(PROFILE+" BLOCKED") for line in lines):
        actual = PROFILE
if actual != PROFILE:
    print("BLOCKED",PROFILE,"| full comparisons, uncertainty and empirical conclusions remain pending.")
""",
        True,
    )
    add("""## 6 · Verify and retrieve

Download the printed ZIP **and** adjacent .sha256 file from Drive or Kaggle output. The ZIP includes tables, the audit, a figure, run metadata, analysis plan, configuration and manifest. Checkpoints remain separately in the seed directories. Keep these private. Import using scripts/ingest_results.py from the matching source version.""")
    add(
        """#@title Inspect verified deliverables
archives = [line.split(" ",1)[1].rsplit(" ",1) for line in lines if line.startswith("Verified ") and ".zip " in line]
if not archives:
    raise RuntimeError("FAIL | No validated export")
name,sha = archives[-1]
archive = Path(name)
assert hashlib.sha256(archive.read_bytes()).hexdigest()==sha
with zipfile.ZipFile(archive) as z:
    index=json.loads(z.read("index.json"))
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in index.items())
    evidence=json.loads(z.read("evidence.json"))
    assert evidence["meta"]["profile"]==actual
    from IPython.display import Markdown, Image, display
    display(Markdown(z.read("AUDIT.md").decode()))
    display(Image(data=z.read("comparison.png")))
print("PASS | verified profile",actual)
print(archive,archive.with_suffix(".sha256"),sep="\\n")
print("Separate checkpoint directory",archive.parent.parent)
""",
        True,
    )
    result = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"name": TARGET.name},
            "unlearnlab": {"source_id": source_id()},
        },
    )
    nb.validate(result)
    return result


def verify():
    doc = nb.read(TARGET, as_version=4)
    nb.validate(doc)
    cell = next(x.source for x in doc.cells if "PAYLOAD = " in x.source)
    raw = base64.b64decode(json.loads(cell.splitlines()[1].split(" = ")[1]))
    if raw != bundle() or doc.metadata.unlearnlab.source_id != source_id():
        raise ValueError("Stale notebook source")
    return doc


if __name__ == "__main__":
    if "--check" not in sys.argv:
        nb.write(notebook(), TARGET)
    verify()
    print("Verified", TARGET, source_id())
