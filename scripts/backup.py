"""Create a restorable snapshot from committed files only. Never contact a remote."""

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd)


def backup(dest):
    if git("status", "--porcelain") or git("branch", "--show-current").strip() != b"dev":
        raise SystemExit("Commit the reviewed dev working tree before creating a release.")
    rev = git("rev-parse", "dev").decode().strip()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"UnlearnLab-{rev[:8]}"
    if out.exists():
        raise SystemExit(f"Snapshot already exists at {out}")
    with TemporaryDirectory(dir=dest) as directory:
        folder = Path(directory)
        release = folder / "snapshot"
        release.mkdir()
        bundle = release / "UnlearnLab.bundle"
        git("bundle", "create", str(bundle), "--all")
        git("bundle", "verify", str(bundle))
        clone = folder / "restore"
        git("clone", "--quiet", "--branch", "dev", str(bundle), str(clone))
        git("fsck", "--strict", cwd=clone)
        if git("rev-parse", "HEAD", cwd=clone).decode().strip() != rev:
            raise ValueError("Restore HEAD differs")
        if set(git("rev-list", "--all").split()) != set(
            git("rev-list", "--all", cwd=clone).split()
        ):
            raise ValueError("History mismatch")
        name = "UnlearnLab-Backup.zip"
        archive = release / name
        source = git("archive", "--format=zip", "--prefix=UnlearnLab/", "dev")
        with zipfile.ZipFile(io.BytesIO(source)) as z:
            files = [k for k in z.namelist() if not k.endswith("/")]
        archive.write_bytes(source)
        with zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as z:
            z.write(bundle, bundle.name)
            z.writestr(
                "RESTORE.txt",
                "Source snapshot in UnlearnLab/\nRestore history in a new folder with\n"
                "git clone -b dev UnlearnLab.bundle UnlearnLab-restored\n"
                "cd UnlearnLab-restored\ngit remote remove origin\n"
                "Then read RESUME_TASK.md. No network access needed for restore.\n"
                f"Snapshot {rev}\n",
            )
        with zipfile.ZipFile(archive) as z:
            if z.testzip() or z.read(bundle.name) != bundle.read_bytes():
                raise ValueError("Archive integrity error")
            expected = {"UnlearnLab/" + k.decode() for k in git("ls-files", "-z").split(b"\0") if k}
            if set(files) != expected or any(
                z.read(k) != (clone / k.split("/", 1)[1]).read_bytes() for k in files
            ):
                raise ValueError("Source differs from restored repository")
        sums = "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (archive, bundle)
        )
        (release / "SHA256SUMS").write_text(sums)
        release.rename(out)
        print(f"Verified {len(files)} files at {rev} in {out}")
        print(sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=ROOT.parent)
    backup(parser.parse_args().dest.resolve())
