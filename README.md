# UnlearnLab

**After a deletion request, how close is an updated classifier to one trained without those examples?** UnlearnLab measures prediction differences, utility, deletion cost and membership leakage on matched examples.

<!-- BEGIN VERIFIED STUDY -->
**CIFAR-10 results pending.** The archive and frozen 5% request have been verified. The checked-in [synthetic smoke audit](results/smoke/AUDIT.md) validates software only. No empirical verdict or training-seed interval is available yet.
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

## Run the study

Upload [UnlearnLab_Complete.ipynb](notebooks/UnlearnLab_Complete.ipynb) to [Colab](https://colab.research.google.com/). Choose **Runtime → Change runtime type → T4 GPU** or another available free GPU. Leave the profile on **full**, choose **Runtime → Run all** and authorize Drive. Follow the [handoff guide](docs/COLAB.md) to resume and import. The notebook contains the study source and needs no GitHub access.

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

## Evidence and limits

The [prospective plan](docs/ANALYSIS_PLAN.md) fixes practical margins and the control test. Deletion is conditional on a single request, and three seeds give imprecise estimates. A weak audit cannot establish forgetting. This benchmark keeps historical checkpoints and cannot certify erasure or legal compliance.

- [Methods and primary sources](docs/METHODS.md) · [Research report](docs/REPORT.md) · [Verification audit](docs/FINAL_AUDIT.md)
- [Colab and recovery](docs/COLAB.md) · [Streamlit deployment](docs/DEPLOYMENT.md) · [Portfolio and interview guide](docs/INTERVIEW.md)
- [Progress](PROJECT_PROGRESS.md) · [Resume or connect GitHub](RESUME_TASK.md) · [Frozen settings](configs/config.yaml)
