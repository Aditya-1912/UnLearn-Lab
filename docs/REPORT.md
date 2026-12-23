# Research report · pre-evaluation edition

## Question

For a fixed 5% random request, can retain-only fine-tuning, regularized ascent or SISA replay approximate their matched references while preserving held-out accuracy and reducing membership distinguishability? How expensive is each operation?

## Verified so far

The official CIFAR-10 data passed archive, class count and split checks. The frozen manifest has 45,000 training, 5,000 validation and 10,000 test examples. The request contains 2,250 unique training IDs, disjoint from the development deletion. The configuration locks the manifest digest. See [progress entries 02–03](../PROJECT_PROGRESS.md).

The synthetic CPU validation [run 82f7ac072f1b4493b35f3a0b00029937](../results/smoke/AUDIT.md) exercised all seven model records, both membership audits and all three timing probes. In that fixture the maximum absolute probability error between SISA replay and fresh SISA was zero. The [underlying record](../results/smoke/evidence.json) stores it at `runs[0].methods.sisa_after.max_probability_error`. This tests replay logic on the tiny model. Synthetic accuracy, attack success and wall time do not estimate CIFAR-10 performance.

## Outstanding evidence

| Question | Evidence required | Current interpretation |
|---|---|---|
| Which candidate fits? | Measured GPU epoch, shard work, storage and time estimates | Pending external pilot |
| Are the updates close enough? | Paired full-seed accuracy and AUC bounds | Pending |
| Is privacy measurable? | Unchanged control gap, interval and matched ROC | Pending |
| Is SISA faster? | Serial latency versus matched fresh SISA and RETRAIN | Pending |
| Is replay numerically consistent? | Maximum error for each primary seed | Pending |

Read the imported full audit and its referenced run IDs when available. A negative or inconclusive result is reportable. If utility fails, report it even with an uninformative control. Examine signed ROC scores, threshold transfer, membership counts and generalization gaps before interpreting weak attacks.

## Budget and scope

| Component | Prospective upper estimate in the selection rule |
|---|---|
| Base and RETRAIN | 3E whole-data epochs each |
| Shards | 3 seeds × 6 ensembles × 5 shards × E full-shard epochs |
| Development | 3E + 4 whole-data epochs |
| Updates | 6 whole-data epochs |
| Audits and export | 15% of training estimate plus five minutes |
| Time limit | Estimate plus 30% reserve must fit nine GPU hours |
| Storage | 299 measured checkpoint sizes plus 0.35 GiB must fit 10 GiB and reported free space |

E is 30 for ResNet-18 or 15 for SmallCNN. Charging full shard sizes and all shards for each replay is conservative about training work. Drive overhead, quota and interrupted sessions remain unpredictable. The uncompressed checkpoint allowance is particularly restrictive for ResNet-18. The prospective rule selects SmallCNN if only it fits. The exact budget table is generated on GPU. No pilot numbers have been imputed.

Optional slice and shard ablations, extra update methods, additional requests, longer seed series, relearning and shadow attacks remain deferred. The first extension would isolate checkpoint granularity by comparing one with five slices at fixed shard count. No optional study should displace a missing primary reference.

## Limits

A single frozen request limits generalization. Three training seeds yield wide intervals and uncertain variance. Population score attacks can miss individual vulnerabilities. Class matching does not control every difference in example difficulty. Large requests can erase most savings from sharding. Historical research checkpoints contain pre-deletion information. Neither an empirical pass nor a weak attack establishes production deletion, legal compliance or differential privacy.
