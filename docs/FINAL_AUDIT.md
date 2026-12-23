# Verification audit

## Readiness by area

| Area | Status | Evidence |
|---|---|---|
| Core implementation | Verified on CPU fixtures | Training, SISA replay, both updates, two audits, reports, recovery, importer and app exercised |
| Notebook | Verified in smoke mode | Embedded source and isolated nbclient execution passed |
| GPU execution | Pending | No CUDA device available on the development host. Colab authorization and Kaggle sessions were not attempted |
| P0 experiments | Pending | Official data and request verified. No target-model training, pilot, tuning, primary timing, seed intervals or empirical verdicts yet |
| Reporting | Synthetic path verified | Import regenerated [audit](../results/smoke/AUDIT.md), [metrics](../results/smoke/metrics.csv), [timing work](../results/smoke/probes.csv), [comparison](../results/smoke/comparison.png) and [ROC](../results/smoke/roc.png) |
| Deployment | Local only | Six pages checked in Chromium and AppTest. Community Cloud publication left to the owner |
| Repository | Local dev | No remote configured. No push, merge or publication attempted |

## Commands and observations

Ran on Linux x86-64 with Python 3.12.14, torch 2.8.0+cpu, torchvision 0.23.0+cpu, a two-CPU quota and 8 GiB cgroup memory. The [progress log](../PROJECT_PROGRESS.md) records intermediate errors and fixes.

| Check | Outcome |
|---|---|
| Fresh venv with the [README installation commands](../README.md), then `python -m pip check` | Clean dependency graph |
| `python -m pytest -q` | 25 passed in 38.59 s. Fourteen Matplotlib/Pyparsing deprecation warnings. No skipped or failed tests |
| `ruff check src scripts tests pages app.py` and `python -m compileall -q src pages scripts app.py` | Passed |
| `python scripts/run.py --profile full --prepare-only` | Official archive, counts, splits and request IDs verified. See identifiers below |
| `python scripts/run.py --profile full` on this CPU | Full marked BLOCKED. Only smoke executed |
| `python scripts/run.py --profile smoke --output runs/release` | All mandatory smoke stages passed. GPU selection and tuning skipped |
| `python scripts/ingest_results.py runs/release/smoke/*/exports/*.zip` | Checksums, source, requests, seed, controls, references, probes and audit arithmetic accepted |
| `python scripts/build_notebook.py --check` | Exact allowlisted source bundle verified |
| `python scripts/check_notebook.py` | Executed smoke in a temporary kernel working directory. Local executed copy in `runs/notebook-smoke.ipynb` |
| `python -m pytest tests/test_app.py -q` | All six views, unavailable state, timing-only request and method switches passed |
| `python -m streamlit run app.py --server.headless=true --server.port=8502 --server.address=127.0.0.1` | Health endpoint ok. Headless Chromium visited every view against the release import without a Streamlit exception. Development server stopped |
| `git fsck --strict` and `python scripts/backup.py --dest ../scratch/preflight` | Local history passed integrity checks. Preflight clone, complete revision set, source bytes and embedded bundle matched |

## Evidence trail

- Official CIFAR Python archive SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. Frozen manifest `33436bf7a6f07c314f55273db78ccb729721c8e296369df96b6c0fbd1ef690ab`. Primary deletion ID `ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5`. These are data checks.
- Software-validation run `82f7ac072f1b4493b35f3a0b00029937` used synthetic seed 0. All checked-in comparison values trace to [evidence.json](../results/smoke/evidence.json). Its [provenance](../results/smoke/provenance.json) records source, export and evidence SHA-256 digests. No comparisons from this run support claims about CIFAR-10.
- The notebook and accepted result bind source digest `8c7220f491aeeff2fc396758d5f7d8dbbea2c83497051bc4463705ab8a7216b3`. Study sources were committed at `bdfc430`. Documentation, generated outputs, the app and backup utilities are outside that digest.

## Review findings

**Leakage and fairness.** The fixed request and development request are disjoint. The tuning test rejects primary or test rows in model selection predictions. Calibration and evaluation IDs are disjoint. Class distributions match within each audit. Both update methods have equal trial counts, with different step and penalty settings declared before evaluation. Test labels never tune a threshold.

**References and recovery.** Tests verify unchanged unaffected shards and bitwise equality for a deterministic tiny replay. Interrupted epochs recover from verified states, and a damaged historical boundary is rebuilt even if the last state survived. Changed configuration or model identity cannot silently reuse a checkpoint. Different profiles use separate directories. Missing seeds prevent a complete export.

**Evidence and risks.** Archive tests exercise unsafe names, changed content, source and request mismatches, wrong references, missing probes and duplicate conflicts. The dashboard checks evidence integrity. Data, checkpoints, private logs, secrets and virtual environments are excluded from Git. The importer cannot establish that an untrusted party performed genuine training. Retain the notebook's printed checksum independently.

**External validation still required.** Colab package compatibility, Drive I/O, GPU determinism, session limits and actual architecture selection need the owner's GPU run. Storage and time estimates are planning assumptions. No optional P1 study was executed. Review per-seed failures, reversed signals and all paired bounds before making scientific claims. See [the handoff guide](COLAB.md).
