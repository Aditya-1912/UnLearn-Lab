# Resume UnlearnLab

The full T4 study is complete. The [PDF](output/pdf/UnlearnLab-Study.pdf), [research report](docs/REPORT.md), [interview guide](docs/INTERVIEW.md), [résumé bullets](results/full/CLAIMS.md) and [validated evidence](results/full/) are ready. No GPU rerun is needed to review them. The Streamlit dashboard runs locally.

## Private repository

[Aditya-1912/UnLearn-Lab](https://github.com/Aditya-1912/UnLearn-Lab/tree/dev) is private. The default branch is `dev`. The initial push preserved the original 15 commits. A fresh GitHub clone matched all 69 files in that initial upload. The [private release](https://github.com/Aditya-1912/UnLearn-Lab/releases/tag/backup-297965fa) preserves the original source backup, T4 ZIP and checksum. The Cloud checkout in `/workspace/UnlearnLab` tracks `origin/dev`.

The [download library](downloads/README.md) includes the accepted T4 and CPU exports, original checksum files and three convenience packages. For the current source and history, use the tracked branch.

## Continue development

In the existing checkout, run `git status -sb` and `git fetch origin` to check for updates. To start in a new directory with an authorized GitHub account, run

```bash
git clone --branch dev https://github.com/Aditya-1912/UnLearn-Lab.git
cd UnLearn-Lab
git status -sb
```

Follow the [local setup](README.md#reproduce-locally) for Python 3.12. Run these checks from the repository root in the activated development environment. Study verification uses the official CIFAR-10 dataset and downloads it if needed.

```bash
python scripts/build_notebook.py --check
python scripts/verify_study.py
python -m pytest -q
python -m streamlit run app.py
```

See the [progress log](PROJECT_PROGRESS.md) for milestones and [verification audit](docs/FINAL_AUDIT.md) for the study source and limitations. For future updates, review staged files with `git diff --cached`, commit on `dev`, verify that `origin` still points to the private repository and run `git push origin dev`. Keep raw exports, credentials, logs, datasets and model checkpoints outside Git.

## Offline recovery

From a clean, committed checkout, run `python scripts/backup.py`. It verifies the ZIP, bundle and file contents in a sibling directory named for the commit. To restore locally, extract the ZIP and run these commands beside the bundle.

```bash
git clone --branch dev UnlearnLab.bundle UnlearnLab-restored
cd UnlearnLab-restored
git remote remove origin
git fsck --strict
```

To reconnect a restored GitHub copy, add the verified remote and check the histories before pushing.

```bash
git remote add origin https://github.com/Aditya-1912/UnLearn-Lab.git
git fetch origin
git log --oneline --left-right dev...origin/dev
```
