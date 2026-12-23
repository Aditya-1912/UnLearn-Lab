# What did replay save after a 5% deletion?

**CIFAR-10 · SmallCNN · Tesla T4 · seeds 1, 2 and 3**

SISA replay matched its freshly trained reference on every evaluated probability in each seed. The request also reached the first slice of every shard, so replay repeated the entire training workload. It took 47.25 seconds on average, compared with 47.21 seconds to rebuild the ensemble. Both membership controls fell below the prespecified minimum effect. The experiment therefore supports a narrow replay result and leaves the privacy question open.

[Research brief](../output/pdf/UnlearnLab-Study.pdf) · [Per-seed audit](../results/full/AUDIT.md) · [Metrics](../results/full/metrics.csv) · [Run IDs](../results/full/provenance.json) · [Prospective plan](ANALYSIS_PLAN.md)

## Question and design

We asked how closely each deletion update reproduces a model trained without the requested records, how much time it takes and whether a black-box observer can distinguish deleted examples from unseen examples. We used 45,000 training images, a separate 5,000-image validation split and the 10,000 official test images. One uniform draw of 2,250 training images was frozen across all methods and evaluation seeds. The remaining 42,750 images formed the retained set.

The [pilot](../results/full/AUDIT.md#pilot-estimates) projected 15.37 hours and 25.28 GiB for ResNet-18, exceeding both the nine-hour and ten-GiB limits. SmallCNN fit at 1.03 hours and 1.19 GiB. Those values are estimates. Recorded data preparation, selection, and the three training and audit stages took [1,776.96 seconds](../results/full/stages.csv) combined, excluding notebook setup, the smoke check and export. The evaluation stages alone took 22.62 minutes.

Development used seed 0 and a separate deletion. Validation accuracy favored a base learning rate of 0.1 (83.20%) over 0.05 (82.32%). Two trials per update selected 200 fine-tuning steps at 0.005 and 20 ascent steps at 0.0001 with a distance penalty of 1.0. The [verified evidence](../results/full/evidence.json.gz) contains all trial scores under `resolved.trials`. The base recipe used 15 epochs. SISA trained five models on five cumulative slices with three epochs per slice. [Methods and primary references](METHODS.md) describe the training and audit procedures.

## Accuracy and time

Means below use the three paired evaluation seeds. Deletion costs are serial, include checkpoint work and exclude original preparation, inference and auditing. The unchanged controls have zero update cost. Accuracy on the deleted images is called forget accuracy. Either direction of departure from the relevant reference can be problematic.

| Method | Retain | Forget | Test | Deletion seconds, mean [95% t interval] |
|---|---:|---:|---:|---:|
| Original | 85.78% | 86.70% | 82.32% | 0 |
| RETRAIN | 85.41% | 83.54% | 82.11% | 69.38 [69.26, 69.50] |
| Fine-tuning | 85.12% | 85.54% | 81.84% | 2.80 [2.72, 2.89] |
| Regularized ascent | 85.76% | 86.86% | 82.31% | 0.42 [0.37, 0.47] |
| SISA before | 59.57% | 59.45% | 59.23% | 0 |
| Fresh SISA | 60.42% | 59.87% | 59.88% | 47.21 [46.91, 47.52] |
| SISA replay | 60.42% | 59.87% | 59.88% | 47.25 [46.91, 47.59] |

**SISA replay.** Replay and fresh SISA each processed 384,621 examples over 3,042 steps per seed. The paired time difference was +0.038 seconds (95% interval −0.002 to +0.078). Probability error and forget/test Jensen–Shannon divergence were zero. Because every shard restarted from initialization, this request provides limited evidence about reuse of later checkpoints. A separate deterministic software test checks a later boundary. The one-example probe exercises a later boundary on the GPU without measuring prediction agreement.

Relative to single-model RETRAIN, replay had a mean paired speedup of 1.47×, but gave up 22.23 percentage points of test accuracy (95% interval −22.44 to −22.02). Pre-deletion SISA was already at 59.23%. The ensemble's utility deficit predates the deletion. The strongest per-class deficit versus RETRAIN was deer (46.33% versus 82.10%). The test gap versus the matched fresh ensemble was zero for every class.

**Single-model updates.** Fine-tuning achieved a mean paired speedup of 24.75× over RETRAIN and regularized ascent 165.06×. Their test differences were −0.28 and +0.20 percentage points. The largest average per-class declines were dog for fine-tuning (−1.90 points) and cat for ascent (−1.93 points). No method crossed the lower forget-accuracy margin on the primary request. Ascent instead classified too many of the deleted images correctly compared with RETRAIN.

## Decisions against matched references

All accuracy differences are in percentage points. Symmetric decisions use 90% paired t intervals. The test check uses a one-sided 95% lower bound. The thresholds are ±2 points on forget accuracy, at least −2 points on test accuracy and ±0.03 on negative-loss AUC. The original single model also missed the forget criterion by retaining a +3.16-point advantage over RETRAIN.

| Update | Forget difference [90%] | Test lower bound | Forget AUC difference [90%] | Combined decision |
|---|---:|---:|---:|---|
| SISA replay vs fresh SISA | 0 [0, 0] | 0 | 0 [0, 0] | Inconclusive |
| Fine-tuning vs RETRAIN | +2.00 [1.48, 2.52] | −0.92 | +0.0156 [0.0121, 0.0191] | Inconclusive |
| Ascent vs RETRAIN | +3.32 [3.09, 3.55] | +0.12 | +0.0184 [0.0150, 0.0218] | Does not meet criteria |

Fine-tuning landed on the mean boundary and its interval extended above it. Ascent's interval lay entirely above the limit. Every update passed the test-accuracy and AUC difference bounds against its own reference. A positive verdict also requires an informative control.

## Membership evidence

Each evaluation contrasted 2,250 members or requested images with 2,250 class-matched test images. A disjoint 1,000 retained and 1,000 validation examples calibrated each control threshold. Negative loss was primary. Higher values consistently indicated membership. The 1%, 5% and 10% false-positive targets had 22.5, 112.5 and 225 expected false positives, respectively, satisfying the resolution rule.

| Model | Forget negative loss | Forget negative entropy | Forget confidence | Retain negative loss |
|---|---:|---:|---:|---:|
| Original | 0.5140 | 0.5042 | 0.5037 | 0.5206 |
| RETRAIN | 0.4958 | 0.4921 | 0.4914 | 0.5128 |
| Fine-tuning | 0.5114 | 0.5025 | 0.5024 | 0.5196 |
| Regularized ascent | 0.5143 | 0.5046 | 0.5045 | 0.5208 |
| SISA before | 0.4998 | 0.4964 | 0.4964 | 0.5031 |
| Fresh SISA and replay | 0.4972 | 0.4912 | 0.4948 | 0.5030 |

Both control differences excluded zero. The original minus RETRAIN gap was +0.0182 (95% interval 0.0135 to 0.0229). SISA before minus fresh SISA was +0.0025 (0.0005 to 0.0046). Neither reached the required practical gap of 0.03. **The privacy assessment is uninformative for both families.** A small detectable shift and an uninformative control can coexist under the frozen rule. We kept below-chance scores signed so a reversed ranking remains visible. The controls' retain-to-test gaps were 3.46 and 0.35 points. Implementation tests checked score direction, class matching and calibration separation.

Within each seed, the paired 1,000-resample bootstrap estimates sampling uncertainty. For example, the fine-tuning AUC differences had 95% bootstrap intervals of [0.0068, 0.0206], [0.0110, 0.0243] and [0.0084, 0.0215]. Training-seed intervals above describe a different source of variation. [ROC curves](../results/full/roc.png), true and false positive counts, threshold metrics and the full intervals are available in the evidence and dashboard.

## Diagnostics and scope

Mean forget/test divergence from RETRAIN was 0.02477/0.02527 nats for fine-tuning and 0.02150/0.02189 for ascent. Cross-seed RETRAIN pair values ranged from 0.02103 to 0.02383 on forget and 0.02180 to 0.02331 on test. These pairs share models and serve only as descriptive context. Label accuracy, distributional divergence and membership ranking answer distinct questions.

| Timing-only request | Affected shards | Examples processed | Seconds, mean [95% t interval] |
|---:|---:|---:|---:|
| 1 | 1 | 64,791 | 7.72 [7.51, 7.94] |
| 10 | 4 | 313,083 | 38.10 [37.62, 38.58] |
| 100 | 5 | 404,130 | 49.56 [49.30, 49.81] |

The [probes](../results/full/probes.csv) all began at the original ensemble. The 100-image request also hit every first slice and left more examples to replay than the primary request. It therefore required more work. No matched fresh timings or privacy decisions were computed for probes.

These findings are conditional on one request, a single selected architecture, three seeds and a particular T4 runtime. A different request could change which checkpoints are reusable. Optional ablations and shadow attacks remain outside this run. Historical checkpoints are retained for reproducibility. This benchmark cannot certify production erasure or legal compliance.
