# Protocol and implementation notes

The [analysis plan](ANALYSIS_PLAN.md) and [configuration](../configs/config.yaml) govern the primary study. This guide explains the implementation and its limits.

## Data and randomness

Torchvision validates the CIFAR-10 Python batches after verification of the archive. Official train indices become `train:i` or `val:i`. Official test indices become `test:i`. The immutable JSON manifest contains label, shard and slice columns, with −1 for held-out assignments. The request lists join by qualified ID. No target labels enter training from validation or test.

| Stream | Key |
|---|---|
| Stratified split | 42 |
| Primary, development | 1701, 1702 on the complement |
| Timing probes | 1703 plus the requested count |
| Assignment | 302, fixed across training seeds |
| Initialization | 1000 times the training seed, plus shard number 1–5 for SISA |
| Order | PCG64 with 711, initialization stream and absolute epoch |
| Augmentation | Torch generator with 87000000 + 10000 times the stream + epoch |
| Calibration and audit | 830–833, identical examples across methods |
| Paired bootstrap | 911 plus the training seed |

Training caches uint8 images on device and batches directly with explicit generators. There are no loader workers. The deterministic subprocess sets the interpreter hash seed and cuBLAS workspace before importing Torch. Unsupported deterministic operations raise. Epoch recovery saves Python, NumPy, Torch and CUDA states, model, optimizer, cosine position, disabled full-precision scaler and deterministic sampler coordinates.

## Methods

Write F for requested examples, R for the retained set, θ₀ for the unchanged model and CE for minibatch mean cross-entropy.

| Output | Procedure | Reference |
|---|---|---|
| ORIGINAL | Train once on R ∪ F. Apply zero updates | RETRAIN |
| RETRAIN | Fresh paired initialization, same recipe on R | Itself |
| Fine-tuning | Minimize CE on batches from R | RETRAIN |
| Regularized ascent | Minimize −CE(F) + λ Σ‖θ − θ₀‖² | RETRAIN |
| SISA before | Mean softmax across unchanged models | Fresh SISA |
| SISA replay | Restore and update affected models, preserve others | Fresh SISA |
| Fresh SISA | Start each shard from its paired initialization with F excluded | Itself |

Independent updates copy ORIGINAL and reset optimizer momentum. Frozen SGD weight decay also applies during updates. Gradient norms are monitored without finite clipping. Partial epochs stop exactly at each update budget. Trials and their objective values are recorded in the resolved plan. The SmallCNN uses three 3×3 convolution blocks with 64, 128 and 256 channels, batch normalization, ReLU, max pooling, global pooling and a linear head. The alternative adapts torchvision ResNet-18 to 32×32 inputs. The smoke-only model pools to 4×4 and applies a linear head.

### Why replay can agree

Each shard sees cumulative slice prefixes. If its earliest deleted row lies in slice j, every earlier training input is unchanged. The checkpoint before j therefore contains the same parameters, running statistics, momentum and scheduler position that fresh training would reach. From j onward, both trajectories use the original assignments, filtered prefix, deterministic order and augmentation. The implementation compares averaged probabilities over every evaluation row. Floating-point differences or nondeterminism can break agreement. Matching the SISA reference does not establish equality to single-model retraining.

### Cost accounting

The observed stage time adds synchronized setup, training and checkpoint work across serial shards. It includes loading boundaries, checkpoint serialization and verification. It excludes reporting, the audit, time offline, log serialization and abandoned partial work. CUDA peak is allocated device memory during the stage. Bytes written are cumulative, including recovery writes. They can exceed the footprint of files retained after pruning. Inference milliseconds per image include model loading, batch evaluation and aggregation. Speedup divides the measured matched reference time by update time. A zero-time control gets N/A. Tiny probes have no matched baseline or privacy verdict. No parallel speedup is projected.

## Audits and statistical checks

The observer has black-box probabilities and correct labels. Log true-label probability, Σ p log p and maximum probability all increase toward predicted membership. Probabilities for logs are floored at 1e−30. For each score the control supplies a threshold that maximizes validation TPR minus FPR. The comparison uses that same threshold. AUC uses the full score ordering and awards half credit to ties. Balanced accuracy is (TPR + 1 − FPR)/2.

Reserve up to 1,000 retained rows for calibration. Sample the retained audit from its complement. Match each positive group to negatives class by class, drawing without replacement. Test controls may overlap between the two audit questions. Each comparison is internally paired. AUC below 0.5 is shown in its original direction. Low-FPR TPR uses the last attainable ROC point at or below the target and requires ten expected false positives.

Each bootstrap resamples the same membership-by-class strata in both models. The resulting percentile interval is conditional on one trained pair. Seed-level t intervals address training variation. Neither accounts for changing requests. Jensen–Shannon divergence is half the sum of KL divergences to the probability midpoint using natural logs. Cross-seed pairs share models and are displayed descriptively.

## Primary reading

Titles and author lists were checked against the linked original records. These papers motivate distinct aspects of the design.

- [Bourtoule et al., Machine Unlearning](https://arxiv.org/abs/1912.03817) introduces sharded, isolated, sliced and aggregated training.
- [Carlini et al., Membership Inference Attacks From First Principles](https://arxiv.org/abs/2112.03570) motivates scrutiny of low false positive rates. The current score audits do not implement LiRA.
- [Kurmanji et al., Towards Unbounded Machine Unlearning](https://arxiv.org/abs/2302.09880) describes SCRUB. It is a deferred extension.
- [Thudi et al., On the Necessity of Auditable Algorithmic Definitions for Machine Unlearning](https://arxiv.org/abs/2110.11891) motivates separating an auditable procedure from observations of a final model.
- [Krizhevsky, CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) documents the source population.
