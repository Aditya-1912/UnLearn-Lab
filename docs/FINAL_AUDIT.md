# Verification audit

## Readiness by area

| Area | Status | Evidence |
|---|---|---|
| Core implementation | CPU and T4 evidence | Training, SISA replay, both updates, two audits, reports, recovery, importer and app exercised |
| Notebook | Smoke executed locally and full export validated | Notebook source digest matches the returned Colab run |
| GPU execution | Completed by owner on Colab | Tesla T4, CUDA 13.0, Python 3.13.18, torch 2.14.1+cu130 and torchvision 0.29.1+cu130 per the uploaded manifest |
| P0 experiments | Complete | Three paired evaluation seeds, 21 model records, nine probes and all 126 score comparisons validated |
| Reporting | Full evidence verified | [Audit](../results/full/AUDIT.md), [metrics](../results/full/metrics.csv), [probes](../results/full/probes.csv), [stages](../results/full/stages.csv) and [brief](../output/pdf/UnlearnLab-Study.pdf) |
| Deployment | Local only | Six pages checked in Chromium and AppTest. Community Cloud publication left to the owner |
| Repository | [Private GitHub repository](https://github.com/Aditya-1912/UnLearn-Lab/tree/dev) | The initial clone matched the 69 files in the original release. The [audit log](../PROJECT_PROGRESS.md) records subsequent checks. [Development and offline recovery instructions](../RESUME_TASK.md) |

## Commands and observations

Ran on Linux x86-64 with Python 3.12.14, torch 2.8.0+cpu, torchvision 0.23.0+cpu, a two-CPU quota and 8 GiB cgroup memory. The [progress log](../PROJECT_PROGRESS.md) records intermediate errors and fixes.

| Check | Outcome |
|---|---|
| Fresh venv with the [README installation commands](../README.md), then `python -m pip check` | Clean dependency graph |
| `python -m pytest -q` | 29 passed in 64.39 s. Fourteen Matplotlib/Pyparsing deprecation warnings. No skipped or failed tests |
| `ruff check src scripts tests pages app.py` and `python -m compileall -q src pages scripts app.py` | Passed |
| `python scripts/run.py --profile full --prepare-only` | Official archive, counts, splits and request IDs verified. See identifiers below |
| `python scripts/run.py --profile full` on this CPU | Full marked BLOCKED. Only smoke executed |
| `python scripts/run.py --profile smoke --output runs/release` | All mandatory smoke stages passed. GPU selection and tuning skipped |
| `python scripts/ingest_results.py runs/release/smoke/*/exports/*.zip` | Checksums, source, requests, seed, controls, references, probes and audit arithmetic accepted |
| `python scripts/ingest_results.py "$FULL_ARCHIVE" --sha256 "$EXPECTED_SHA"` | Full archive and separately supplied checksum accepted. Gzip snapshot reproduces the exact original evidence bytes |
| `python scripts/verify_study.py --archive "$FULL_ARCHIVE"` | Matched official data, 21 CSV model rows, nine probes, calibration separation and replay counts. Compared fields by name after sorted JSON changed column order |
| `python scripts/build_notebook.py --check` | Exact allowlisted source bundle verified |
| `python scripts/check_notebook.py` | Executed smoke in a temporary kernel working directory. [Executed smoke copy](../notebooks/UnlearnLab_Smoke_Executed.ipynb) with the temporary directory name removed from output |
| `python -m pytest tests/test_app.py -q` | All six views, unavailable state, timing-only request and method switches passed |
| `python -m streamlit run app.py --server.headless=true --server.port=8502 --server.address=127.0.0.1` | Health endpoint ok. Headless Chromium visited every view against the release import without a Streamlit exception. Development server stopped |
| `git fsck --strict` and `python scripts/backup.py --dest ../scratch/preflight` | Local history passed integrity checks. Preflight clone, complete revision set, source bytes and embedded bundle matched |

## Evidence trail

- Official CIFAR Python archive SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Frozen manifest `33436bf7a6f07c314f55273db78ccb729721c8e296369df96b6c0fbd1ef690ab`. Primary deletion ID `ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5`. These are data checks.
- Software-validation run `82f7ac072f1b4493b35f3a0b00029937` used synthetic seed 0. All checked-in comparison values trace to [evidence.json](../results/smoke/evidence.json). Its [provenance](../results/smoke/provenance.json) records source, export and evidence SHA-256 digests. No comparisons from this run support claims about CIFAR-10.
- The notebook and both accepted profiles bind source digest `8c7220f491aeeff2fc396758d5f7d8dbbea2c83497051bc4463705ab8a7216b3`. The original study sources are at [`bdfc430`](https://github.com/Aditya-1912/UnLearn-Lab/commit/bdfc430c2694890cd55797ac119aab2d91a787a5). Documentation, generated outputs, the app and backup utilities are outside that digest.

## Review findings

**Leakage and fairness.** The fixed request and development request are disjoint. The tuning test rejects primary or test rows in model selection predictions. Calibration and evaluation IDs are disjoint. Class distributions match within each audit. Both update methods have equal trial counts, with different step and penalty settings declared before evaluation. Test labels never tune a threshold.

**References and recovery.** Tests verify unchanged unaffected shards and bitwise equality for a deterministic tiny replay. Interrupted epochs recover from verified states, and a damaged historical boundary is rebuilt even if the last state survived. Changed configuration or model identity cannot silently reuse a checkpoint. Different profiles use separate directories. Missing seeds prevent a complete export.

**Evidence and risks.** Archive tests exercise unsafe names, changed content, source and request mismatches, wrong references, missing probes and duplicate conflicts. The dashboard checks evidence integrity. Data, checkpoints, private logs, secrets and virtual environments are excluded from Git. The importer cannot establish that an untrusted party performed genuine training. Retain the notebook's printed checksum independently.

## Returned GPU evidence

The original ZIP SHA-256 was `0082f115efc2b88a3577e56d2b38cb05d0489ef080ed8afc54b50a7014a15eac`. The [provenance file](../results/full/provenance.json) records all three run IDs and the SHA-256 of the uncompressed evidence. The [private backup tag](https://github.com/Aditya-1912/UnLearn-Lab/tree/backup-297965fa) preserves the original ZIP, including its export journal and a separate checksum. The [download library](../downloads/README.md) includes the same T4 archive and the accepted synthetic export. Local working logs and checkpoints stay outside Git. Reproduction uses the frozen source, config and plan. Post-run changes covered the local importer, validation, app and presentation.

| Seed | Run ID | Training and audit time |
|---|---|---:|
| 1 | `a0de66824c88433eaed2f9e514ca2849` | 452.33 s |
| 2 | `39dd61a0fc4e4acf98f604f2dc5a1d18` | 454.19 s |
| 3 | `f3eafd1b98f6443ebd39ec23c0bafba5` | 450.80 s |

The recorded preparation, selection and evaluation stages totaled 1,776.96 seconds. These are reported stage durations, excluding notebook setup, smoke and final export. The uploaded export contains no model weights or per-example predictions. Validation checked consistency, provenance, labels, ROC areas, paired calculations and workload. It did not independently rerun GPU training or recompute all bootstrap draws from raw predictions.

All three SISA replay errors were zero. The full request hit every shard's first slice. Fine-tuning was inconclusive at the forget-accuracy boundary. Ascent exceeded that margin. Both control gaps were too small for an informative privacy assessment. See [the full interpretation](REPORT.md). Optional P1 studies, Kaggle execution and hosted Streamlit deployment were outside this run.
