# Resume UnlearnLab

**Branch** `dev` in `/workspace/UnlearnLab`. CPU implementation, release import, notebook smoke and local UI passed. See [final audit](docs/FINAL_AUDIT.md) and [progress](PROJECT_PROGRESS.md). GPU evaluation, optional extensions, GitHub and public deployment remain pending.

1. Upload [the notebook](notebooks/UnlearnLab_Complete.ipynb) to Colab. Choose a free GPU, leave `full`, select **Runtime → Run all** and authorize Drive. Repeat to resume. Retrieve the printed ZIP and adjacent checksum. [Details](docs/COLAB.md).
2. Back in this workspace, use the actual full archive path.

```bash
cd /workspace/UnlearnLab
source .venv/bin/activate
git status -sb
python -m pytest -q
python scripts/ingest_results.py "$FULL_ARCHIVE"
python -m streamlit run app.py
```

3. Review `results/full/`, claims and README before committing. Current accepted software evidence is in `results/smoke/`. Local recovery states are under ignored `runs/`.
4. Only after the owner provides the URL and the empty private UnlearnLab destination is verified, set `REPOSITORY_URL` and run

```bash
git remote add origin "$REPOSITORY_URL"
git push -u origin dev
```

No remote currently exists. No force push or merge. From a clean committed tree, `python scripts/backup.py` creates `../UnlearnLab-<short-commit>/` with ZIP, bundle and SHA256SUMS. To restore with history in a new directory, run `git clone -b dev UnlearnLab.bundle UnlearnLab-restored` and remove only the restored clone's local bundle remote using `git -C UnlearnLab-restored remote remove origin`. Recreate the environment from the [README](README.md).
