# Resume UnlearnLab

The full T4 study is complete. The [PDF](output/pdf/UnlearnLab-Study.pdf), [research report](docs/REPORT.md), [interview guide](docs/INTERVIEW.md), [résumé bullets](results/full/CLAIMS.md) and [validated evidence](results/full/) are ready. No GPU rerun is needed to review them. The Streamlit dashboard runs locally.

## Private upload

The owner reported switching the repository to private. The GitHub App has access to selected repositories, and its list did not include `Aditya-1912/UnLearn-Lab` at the last check. The owner can add it under **GitHub Settings → Applications → Installed GitHub Apps → ChatGPT Codex Connector → Configure → Repository access**. Preserve existing selections and keep the repository private.

Once it is listed, use the original checkout to verify the owner, repository ID, private visibility, push permission and empty remote before the first upload. The command stops on a mismatch.

```bash
cd /workspace/UnlearnLab
(
  set -eu
  test "$(git remote get-url --push origin)" = https://github.com/Aditya-1912/UnLearn-Lab.git
  test -z "$(git status --porcelain)"
  refs=$(git ls-remote origin)
  test -z "$refs"
  test "$(gh api repos/Aditya-1912/UnLearn-Lab --jq '[.id,.owner.id,.visibility,.private,.permissions.push]|join(" ")')" = "1509290723 175322630 private true true"
  git push -u origin dev
)
```

## Continue development

Use the `dev` branch of [Aditya-1912/UnLearn-Lab](https://github.com/Aditya-1912/UnLearn-Lab). Use only the original development history. The approved destination is private. Check visibility before every upload.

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

See the [progress log](PROJECT_PROGRESS.md) for milestones and [verification audit](docs/FINAL_AUDIT.md) for the study source and limitations. For future updates, review staged files with `git diff --cached`, commit on `dev` and run `git push origin dev`. Keep raw exports, credentials, logs, datasets and model checkpoints outside Git.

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
