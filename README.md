# UnlearnLab

**After a deletion request, how close is an updated classifier to one trained without those examples?** UnlearnLab measures prediction differences, utility, deletion cost and membership leakage on matched examples.

[Two-page PDF](output/pdf/UnlearnLab-Study.pdf) · [Research report](docs/REPORT.md) · [Per-seed results](results/full/AUDIT.md) · [Interview preparation](docs/INTERVIEW.md) · [Résumé bullets](results/full/CLAIMS.md)

**[Download the project](downloads/UnlearnLab-Project.zip)** · [Study pack](downloads/UnlearnLab-Study-Pack.zip) · [Results ZIP](downloads/UnlearnLab-Results.zip) · [Original Colab export](downloads/UnlearnLab-full-deb03603b721.zip) · [All downloads and checksums](downloads/README.md)

**SISA replay matched fresh SISA exactly across all three seeds.** Every first slice was affected, so both repeated the same training work. Replay took 47.25 s versus 47.21 s for a fresh ensemble. Single-model RETRAIN took 69.38 s and achieved 82.11% test accuracy, 22.23 percentage points above replay. Both membership controls were too weak to support a positive privacy verdict.

<!-- BEGIN VERIFIED STUDY -->
**CIFAR-10 · smallcnn · three paired seeds · one 2,250-image deletion.** Deltas compare each update with its matched reference. Forget accuracy measures correct predictions on deleted examples. Differences in accuracy use percentage points (pp). Brackets show 95% t intervals across seeds.

| Update | Reference | Test accuracy | Δ forget (pp) | Δ AUC | Deletion (s) | Decision |
|---|---|---:|---:|---:|---:|---|
| SISA replay | Fresh SISA | 59.88% | 0.00 [0.00, 0.00] | 0.0000 [0.0000, 0.0000] | 47.25 [46.91, 47.59] | INCONCLUSIVE |
| Fine-tuning | RETRAIN | 81.84% | 2.00 [1.23, 2.77] | 0.0156 [0.0104, 0.0208] | 2.80 [2.72, 2.89] | INCONCLUSIVE |
| Regularized ascent | RETRAIN | 82.31% | 3.32 [2.98, 3.66] | 0.0184 [0.0134, 0.0234] | 0.42 [0.37, 0.47] | DOES NOT MEET CRITERIA |

Control gaps on the primary membership audit were +0.0182 AUC for single models and +0.0025 for ensembles. The prespecified privacy check requires an absolute gap of at least 0.03 and a 95% interval excluding zero.

[Seed results and control checks](results/full/AUDIT.md) · [Validated claims](results/full/CLAIMS.md)
<!-- END VERIFIED STUDY -->

```mermaid
flowchart LR
  A[CIFAR-10] --> B[Freeze split and deletion IDs]
  B --> C[Pilot and tune on seed 0]
  C --> D[Freeze model and recipe]
  D --> E[Original and updates]
  D --> F[SISA before and replay]
  D --> G[Fresh retrain and fresh SISA]
  E --> H[Matched audits and cost]
  F --> H
  G --> H
  H --> I[Paired reports and dashboard]
```

## Explore the saved study

[Browse all six dashboard views](docs/dashboard/README.md) · [Full experiment files](results/full/) · [Synthetic software checks](results/smoke/)

[![UnlearnLab dashboard showing the verified three-seed study](docs/dashboard/home.png)](docs/dashboard/README.md)

The dashboard reads the validated T4 export. You can explore it on a CPU without downloading CIFAR-10. With Python 3.12 on Linux or macOS and an account with access to the private repository, run

```bash
git clone --branch dev https://github.com/Aditya-1912/UnLearn-Lab.git
cd UnLearn-Lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For a quick review, open the [comparison chart](results/full/comparison.png), [ROC curves](results/full/roc.png), [metrics table](results/full/metrics.csv) or [verification audit](docs/FINAL_AUDIT.md). The [interview guide](docs/INTERVIEW.md) includes three timed pitches and answers to project-specific questions.

## Reproduce the study

Download [UnlearnLab_Complete.ipynb](notebooks/UnlearnLab_Complete.ipynb) and upload it to [Colab](https://colab.research.google.com/) with **File → Upload notebook**. No repository access is needed by Colab. Choose **Runtime → Change runtime type → T4 GPU** or another available free GPU. Leave the profile on **full**, choose **Runtime → Run all** and authorize Drive. Follow the [handoff guide](docs/COLAB.md) to resume and import. The notebook embeds the study source.

For a recorded software check, open the [executed CPU notebook](notebooks/UnlearnLab_Smoke_Executed.ipynb). It used synthetic data. The GPU warning describes that CPU session only. The [three-seed T4 results](results/full/AUDIT.md) come from the separate Colab export.

## Reproduce locally

Tested on Linux with Python 3.12. From the repository root use a fresh environment. The first install selects CPU wheels for Linux x86-64. On CUDA hosts use the matching official GPU wheels instead.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchvision==0.23.0+cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/run.py --profile smoke
python -m streamlit run app.py
```

| Goal | Command |
|---|---|
| Verify official data on CPU | `python scripts/run.py --profile full --prepare-only` |
| Reproduce replay and matched references | `python scripts/run.py --profile smoke --method sisa_after --scenario random5 --seed 0` |
| Probe ten deletions | `python scripts/run.py --profile smoke --method sisa_after --scenario probe10 --seed 0` |
| GPU development diagnostic | `python scripts/run.py --profile quick` |
| GPU primary study | `python scripts/run.py --profile full` |
| Validate embedded source and execute smoke | `python scripts/build_notebook.py --check && python scripts/check_notebook.py` |

Methods are `original`, `retrain`, `finetune`, `ascent`, `sisa_before`, `sisa_after`, `sisa_fresh` and `all`. Profiles constrain seeds and scenarios. The runner resolves controls and references. The default `all` includes the 1, 10 and 100 timing probes. A selected subset gets its own report. Complete exports require every mandatory comparison and seed. On a CPU, a GPU request prints BLOCKED and runs synthetic validation only.

With development dependencies, `python scripts/verify_study.py` checks the snapshot against the official CIFAR-10 data. Add `--archive "$FULL_ARCHIVE"` to compare the original ZIP as well. To regenerate the reviewed PDF edition, install `reportlab==4.4.9` and run `python scripts/build_brief.py`. Its conclusions are bound to the verified evidence digest.

## Evidence and limits

The [prospective plan](docs/ANALYSIS_PLAN.md) fixes practical margins and the control test. Deletion is conditional on a single request, and three seeds give imprecise estimates. A weak audit cannot establish forgetting. This benchmark keeps historical checkpoints and cannot certify erasure or legal compliance.

- [Methods and primary sources](docs/METHODS.md) · [Research report](docs/REPORT.md) · [Verification audit](docs/FINAL_AUDIT.md)
- [Colab and recovery](docs/COLAB.md) · [Streamlit deployment](docs/DEPLOYMENT.md) · [Portfolio and interview guide](docs/INTERVIEW.md)
- [Progress](PROJECT_PROGRESS.md) · [Resume or restore the project](RESUME_TASK.md) · [Frozen settings](configs/config.yaml)
