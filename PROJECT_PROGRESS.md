# UnlearnLab progress

The T4 study is complete. See [the latest GitHub milestone](#17--repository-and-evidence-audit) and [recovery instructions](RESUME_TASK.md). Earlier entries record the state at each milestone.

## 01 · Isolated workspace and protocol

- Ran `git init -b dev UnlearnLab`, `git status -sb`, `git remote -v`, `lscpu`, `df -h .` and checked cgroup limits. Empty local dev, no remotes or inherited project instructions. No push attempted.
- Default Cloud Linux x86_64, Python 3.12.14, AMD EPYC 9V74, three visible logical CPUs with two CPUs of quota, 8 GiB cgroup RAM, 7.5 GiB available disk initially. No nvidia-smi. Local runtime is for validation only. Colab and Kaggle are external, no sign-in or GPU time used.
- HTTPS checks reached PyPI, PyTorch CPU index, Toronto CIFAR archive (200 after redirect) and arXiv metadata for all four cited papers. Started clean `python -m venv .venv` install. The host pip launcher had an invalid shebang, using python -m pip.
- Committed decision rules before any evaluation. Five-day scope prioritizes P0. Optional comparisons remain frozen until P0 fits a measured budget. No empirical claims.

## 02 · Data and requests

- Downloaded the public 170,498,071-byte CIFAR-10 archive to ignored data/, checked MD5 c58f30108f718f92721af3b95e74349a and locked SHA-256 in the loader. No model training. Synthetic label check with PYTHONPATH=src returned [2250, 2250, 1, 10, 100] for primary, development and probes.
- Added deterministic split and manifest code plus seven data tests. Clean installation and official-data verification running separately.

## 03 · Training, recovery and SISA

- Clean venv installed torch 2.8.0+cpu, torchvision 0.23.0+cpu and requirements-dev.txt. CUDA unavailable. Initial concurrent test launches raced installation (pytest and sklearn missing before completion). Retried after pip finished. `python -m pip check` clean, `python -m pytest -q` 10 passed in 8.07 s CPU.
- Verified torchvision checksums, 60,000 images, split counts and official manifest SHA-256 33436bf7a6f07c314f55273db78ccb729721c8e296369df96b6c0fbd1ef690ab. Frozen primary ID ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5. Dataset ignored. No CIFAR training.
- Tiny tests covered exact replay from slice 2, unchanged unaffected shards, gradient signs, corrupt checkpoint recovery and identity conflicts. Full precision with disabled scaler, explicit generators and zero loader workers. No GPU use.

## 04 · Audit and statistical rules

- Added matched calibration and evaluation, three oriented scores, ROC resolution limits, class-stratified paired bootstrap, utility, divergence and statistical decisions. `python -m pytest -q` passed 14 tests in 9.86 s on CPU. Tested known forward and reverse signals, no calibration overlap and uncertain, weak, failing and passing cases.
- Synthetic tests exercise software only. No P0 or GPU time.

## 05 · CLI, GPU selection, archive and report

- Implemented measured budget estimates, tuning and frozen recipe, subprocess runner, JSONL provenance, selectors, paired reporting and strict exchange. Partial runs cannot produce a complete export.
- First CPU smoke ascent/random5 seed 0 run d32365c0df254113b95b5716d7d9b78c hit ModuleNotFoundError in the report stage during incremental development. Preserved local run and added exchange module. Reran the subset successfully (4e28219ff4b846dfb4af4e4d982e271d), then `python scripts/run.py --profile smoke` succeeded (2529777c837449fabe28c9723d609d5e). Imported to scratch with scripts/ingest_results.py. No GPU time.
- `python scripts/run.py --profile full --prepare-only` verified all real IDs. Without --prepare-only this host correctly reported full BLOCKED and reused validated smoke results only. No full training or timing performed.

## 06 · Notebook handoff

- `python scripts/build_notebook.py` embedded the allowlisted bundle. `python scripts/check_notebook.py` passed end to end in smoke mode in an isolated kernel directory. Executed copy at runs/notebook-smoke.ipynb, ignored. CPU only. No Drive authorization, Kaggle or CUDA execution.
- `python -m pytest -q` 18 passed in 30.66 s, including resume and archive corruption tests. Matplotlib issued 14 upstream Pyparsing deprecation warnings. IPython selected a temporary profile on the read-only home directory.

## 07 · Streamlit dashboard

- Launched `python -m streamlit run app.py --server.headless=true --server.port=8501 --server.address=127.0.0.1` against the imported synthetic run. Health returned ok. Headless Chromium visited all six views and captured screenshots. Inspected home and MIA views. No deployment or external publication.
- AppTest caught unsupported Altair width parameter in pinned Streamlit. Replaced with use_container_width and used inline ROC data to handle full-sized curves. `python -m pytest tests/test_app.py -q` with UNLEARN_RESULTS pointing to the import passed both tests, including missing evidence and timing-only mode. CPU only.

## 08 · Recovery and evidence review

- Added integrity checks for historical SISA boundaries, frozen settings, cached reference predictions, ROC area, FPR resolution and selection provenance. Added pilot OOM accounting, ROC figure, pilot table and detailed statistical bounds. Full imports update only the delimited results block in README. Dashboard verifies the imported evidence digest.
- `python -m pytest tests/test_training.py tests/test_exchange.py -q` 11 passed in 40.29 s on CPU. Added real architecture forward checks on synthetic tensors, tiny tuning isolation test and replay boundary repair. No target-model evaluation. Regenerate the notebook from this source before release.

## 09 · Self-contained release and verified import

- From bdfc430 regenerated the notebook and ran `python scripts/build_notebook.py --check`, `python scripts/check_notebook.py`, `python scripts/run.py --profile smoke --output runs/release`, then imported the paired ZIP and checksum using scripts/ingest_results.py. Accepted seed 0 run 82f7ac072f1b4493b35f3a0b00029937, seven method records, three probes and both audits. Synthetic examples only. Source digest 8c7220f491aeeff2fc396758d5f7d8dbbea2c83497051bc4463705ab8a7216b3.
- Reviewed safe dashboard metadata and artifacts before staging. `python -m pytest -q` passed 25 tests in 38.59 s CPU, 14 Matplotlib/Pyparsing deprecation warnings. `python -m pip check` clean. Added handoff, README and deployment instructions. No external services or GPU sessions started.

## 10 · Research report and portfolio

- Documented methods, verified primary references, budget estimates, limitations, three explanations, 18 interview questions and three implementation-backed résumé bullets. Added a bundle and ZIP creation script with offline clone and file comparisons.
- The release UI rerun found the previous server still occupying 8501. Stopped the project-owned process and checked the final imported results on 127.0.0.1:8502. Health ok and six Chromium navigation checks passed. Earlier browser still attached to the retired instance timed out. The fresh browser completed. `ruff check src scripts tests pages app.py` and compileall passed. No GPU usage.

## 11 · Final audit and restore checks

- Repeated real-data verification with `python scripts/run.py --profile full --prepare-only --output ../scratch/real-data-validation` from the release code. Same manifest and request digests. No training on CIFAR-10.
- `python scripts/run.py --profile smoke --method sisa_after --scenario probe10 --seed 0 --output ../scratch/probe-validation` produced only a timing record and correctly skipped complete export. Validated b72a9b401b3b4830ad9bd4db32752bb9 contained no audit method records.
- `python scripts/backup.py --dest ../scratch/preflight` verified the local dev clone at 33fcc18 and every tracked source file against the ZIP. The release command `python scripts/backup.py` repeats these checks and writes to the sibling directory named for the final dev commit. See RESUME_TASK.md for restoration and eventual private push.
- CPU-only validation, zero GPU hours and no paid resources. Core implementation tested, CUDA and hosted deployment pending. Deferred P1 to protect the primary experiment. No remote connected and no network Git operations performed.

## 12 · Verified Colab return and dashboard

- The owner returned the full T4 export. The archive SHA-256 matched the separately supplied checksum, 0082f115efc2b88a3577e56d2b38cb05d0489ef080ed8afc54b50a7014a15eac. The exact study source, recipe, request, calibrated comparisons and run hashes passed the original importer. The model was SmallCNN. See results/full/provenance.json and stages.csv.
- Ran `python scripts/ingest_results.py "$FULL_ARCHIVE" --sha256 "$EXPECTED_SHA"` and `python scripts/verify_study.py --archive "$FULL_ARCHIVE"`. Independently matched official CIFAR labels, splits and IDs, tested disjoint calibration and reconstructed every replay example and step count. The initial CSV comparison flagged field order changes after sorted JSON serialization. Matched by column name and seed/method or seed/count. All 21 method rows and 9 probe rows agreed. No scientific code or thresholds changed.
- Preserved the exact evidence bytes in gzip and published only aggregate metrics, digests, figures and sanitized stage times. `python -m pytest tests/test_app.py -q` passed 3 tests in 20.65 s on the full import, including switching seeds, checking the failing verdict and switching back to smoke. Notebook source verification passed.
- The uploaded run records 1,776.96 seconds across preparation, selection and three training/audit stages. This excludes export and notebook overhead. No local GPU training repeated. All three seeds matched fresh SISA probabilities. Both controls missed the 0.03 AUC threshold. No positive forgetting conclusion.
- Owner requested a new private GitHub destination. The connector lacks a create-repository operation. The authenticated GitHub API returned HTTP 403, Resource not accessible by integration, during repository creation. No code was pushed.

## 13 · Measured report, portfolio and release

- Updated the research report, final audit, interview answers, résumé evidence, deployment guidance and README to reflect the full T4 run. The report distinguishes matched SISA cost from single-model retraining, keeps interval uncertainty separate from examples and explicitly records the weak control gates.
- Added full-study regression checks for all 126 ROC areas, threshold statistics, matched costs, seed coverage, provenance, decisions and paired bounds. Ran `python -m pytest -q` with 29 passed in 64.39 seconds and 14 upstream Matplotlib/Pyparsing deprecation warnings. The health endpoint and all six Chromium page checks passed on localhost port 8502 with full results. Stopped the local test server. No Streamlit publication.
- Repeated the real ZIP import to check duplicate handling. Rechecked `python -m pip check`, Ruff, compileall and Markdown links. Built `output/pdf/UnlearnLab-Study.pdf` with ReportLab 4.4.9, inspected both rendered pages and verified the extracted numbers and all three run IDs. CPU-only postprocessing.
- The main study is complete. P1 is outside this release. GitHub repository creation remains blocked by the integration's HTTP 403. No push or remote configuration took place. A fresh `python scripts/backup.py` creates and verifies both release files outside Git.

## 14 · GitHub release preparation

- Verified that the owner created the empty repository [Aditya-1912/UnLearn-Lab](https://github.com/Aditya-1912/UnLearn-Lab). The earlier repository creation error no longer blocks the project.
- Prepared a separate offline copy using GitHub no-reply attribution and compared file trees, messages and timestamps across all 13 milestones. All matched. The owner selected a private repository. The private upload will use the original history to preserve commit IDs. New commits use GitHub no-reply attribution.
- Reviewed the historical files, embedded notebook, PDF text, compressed evidence and commit messages for sensitive content. Kept credentials, private logs, local run archives, datasets and weights out of Git. Added direct links to the research, interview and reproduction materials.
- Ran `python scripts/build_notebook.py --check` and `python scripts/verify_study.py --archive "$FULL_ARCHIVE" --data "$CIFAR_CACHE"`. The source and evidence digests, 21 model records and nine timing probes matched. Ran `python -m pytest -q` on the reviewed copy. All 29 tests passed in 64.60 seconds with 14 upstream deprecation warnings. CPU checks only.
- Checked all 67 local Markdown links, `python -m pip check`, `python -m ruff check src scripts tests pages app.py` and `git diff --check`. All passed. The release contains 69 tracked files.
- The authenticated integration returned HTTP 403 when changing repository visibility. GitHub still reported public access and no refs. No files were uploaded. The owner must change visibility before the first push. See [the current repository status](RESUME_TASK.md#private-repository).

## 15 · Private repository access and restore test

- The owner reported changing visibility to private. The GitHub API returned HTTP 404 for the repository, and `git ls-remote origin` returned HTTP 403. The connector uses selected repository access and did not list the repository ID. The owner must grant the connector access to this repository before the private state can be verified. No files were pushed.
- Checked `sha256sum -c SHA256SUMS` and restored the `bec39de` bundle into a fresh directory. Ran `git fsck --strict`, `python scripts/build_notebook.py --check` and `python -m pytest -q` using the existing Python environment. All 29 tests passed in 66.27 seconds with 14 upstream deprecation warnings. The restored tree stayed clean. No GPU usage.

## 16 · Verified private GitHub upload

- The owner granted the connector access to [Aditya-1912/UnLearn-Lab](https://github.com/Aditya-1912/UnLearn-Lab/tree/dev). Verified the owner, repository ID, private visibility, write access and empty remote before running `git push -u origin dev`. GitHub set `dev` as the default branch.
- Cloned the remote into a fresh directory, ran `git fsck --strict` and compared the commit list, Git tree and file bytes with the original checkout. All 15 commits through [`20bcc31`](https://github.com/Aditya-1912/UnLearn-Lab/commit/20bcc31a82895d8496a649c7f0b3f6aaf7065375) and all 69 files matched. Verified private visibility again. No GPU work or deployment was needed.
- Updated the [resume guide](RESUME_TASK.md) for ongoing development and offline recovery. The project includes the study source, notebook, dashboard, PDF, reports, interview preparation, résumé bullets, validated results and tests. Local credentials, datasets, checkpoints and raw run archives remain outside Git.

## 17 · Repository and evidence audit

- Compared a fresh GitHub mirror with the original checkout. GitHub listed one branch, `dev`, at `297965f`, plus the separate `backup-297965fa` tag. The original 16 development commits and all 69 files matched. The three tagged files matched the original project ZIP, full experiment ZIP and checksum. Verified the source snapshot and embedded bundle.
- Rechecked both accepted exports with the project's validator. The evidence bytes, source digests, run IDs and independent checksums agreed. Re-imported both profiles outside the checkout. All four plots, both metrics tables, both probe tables and both provenance files matched the checked-in versions byte for byte. The importer renders plots from the recorded evidence.
- Ran `python scripts/verify_study.py --archive "$FULL_ARCHIVE"` against the official CIFAR-10 cache. All 21 model rows, nine probes, calibration groups and replay counts agreed. No GPU retraining or replacement of experimental results.
- Ran `python scripts/build_notebook.py --check`, `python -m pip check`, Ruff and the full test suite. All 29 tests passed with 14 upstream deprecation warnings. Checked [six Streamlit views](docs/dashboard/README.md) locally in Chromium against the full study. Added the [recorded CPU notebook](notebooks/UnlearnLab_Smoke_Executed.ipynb) after replacing its temporary output directory with a placeholder. The notebook used synthetic inputs in an independent software check.
- Added the [download library](downloads/README.md) and checksums. The project, results and study ZIPs contain the original bytes from revision `d23f6f0`. The T4 export and checksum also remain on the original backup tag. The CPU export matches the smoke provenance. Superseded synthetic exports, raw working logs, data, weights, caches and unrelated files are excluded.
