# Resume UnlearnLab

**Branch** `dev` in `/workspace/UnlearnLab`. The full T4 study is imported under `results/full/`. No GPU rerun is needed. See [progress](PROJECT_PROGRESS.md). The [study brief](output/pdf/UnlearnLab-Study.pdf), [research report](docs/REPORT.md), [audit](docs/FINAL_AUDIT.md) and [résumé evidence](results/full/CLAIMS.md) are ready. GitHub is the remaining handoff.

```bash
cd /workspace/UnlearnLab
source .venv/bin/activate
python scripts/verify_study.py
python -m pytest -q
python -m streamlit run app.py
```

GitHub denied repository creation to the integration (HTTP 403). The owner can create the empty private target using `gh repo create Aditya-1912/UnlearnLab --private` in their own authenticated GitHub CLI. Once the owner confirms the destination, verify its ownership, visibility and empty state, set `REPOSITORY_URL`, then run

```bash
git remote add origin "$REPOSITORY_URL"
git push -u origin dev
```

No remote currently exists. No force push or merge. From a clean committed tree, `python scripts/backup.py` creates `../UnlearnLab-<short-commit>/` with ZIP, bundle and SHA256SUMS. To restore with history in a new directory, run `git clone -b dev UnlearnLab.bundle UnlearnLab-restored` and remove only the restored clone's local bundle remote using `git -C UnlearnLab-restored remote remove origin`. Recreate the environment from the [README](README.md).
