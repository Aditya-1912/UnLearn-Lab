# Presenting UnlearnLab

## 30 seconds

I built a reproducible benchmark for machine unlearning. After a deletion request, it compares an updated image classifier with a fresh model trained without those examples. It measures accuracy, elapsed time and what a membership observer can still detect. On CIFAR-10, SISA replay matched a fresh ensemble in all three seeds. The request reached every first slice, so replay repeated the full training workload. Both privacy controls were too weak to establish forgetting.

## 60 seconds

A classifier can become worse on deleted images and still reveal that those images were special. I wanted to measure both effects. In UnlearnLab, I freeze the deletion IDs, prepare an unchanged control and compare each method to a matched reference. Fine-tuning and regularized gradient ascent use single-model retraining. SISA splits the dataset into shards and slices, so I compare its checkpoint replay with a fresh ensemble built from the same assignments.

I measure probability differences, accuracy and time. A separate audit asks whether loss, entropy or confidence distinguishes deleted images from class-matched unseen images. A weak unchanged control prevents a positive conclusion. In the T4 study, replay and fresh SISA each took about 47 seconds. Both produced identical probabilities. Fine-tuning took 2.8 seconds, but its accuracy difference on the deleted examples was too uncertain to establish equivalence. Both control gaps fell below the prespecified threshold.

## Two minutes

Suppose a person asks to have an example removed from a model's training history. A drop in accuracy on that example sounds encouraging, but a fresh model might still classify it correctly. Very low confidence might even help an observer identify the deletion. I built UnlearnLab to make the comparison explicit.

The primary protocol freezes a random request from the CIFAR-10 training split. A separate development request and validation split guide tuning. The notebook measures GPU cost before choosing an architecture and commits to one recipe for all paired evaluation seeds.

For a conventional classifier, my reference trains from initialization on the retained examples. I compare that with retaining the original checkpoint, fine-tuning on retained samples and ascending the deleted samples’ loss with a penalty for parameter drift. SISA has its own reference. Each shard trains on cumulative slices. If deletion first affects a later slice, I can restore an earlier checkpoint. I test the resulting ensemble against rebuilding all shards with the same assignments. A large request could touch every shard, so the timing report also records how much work was actually repeated.

Then I examine membership inference. The observer has predicted probabilities and true labels. I match classes and keep threshold calibration separate from evaluation. I compare the same examples across the control, update and reference. I report paired sample uncertainty separately from variability across training seeds.

I also decided what would count as evidence before training. A small mean gap can still be inconclusive if the interval is wide. If the unchanged model already looks like the reference, the attack may tell us very little. The workflow preserves those outcomes.

The T4 experiment returned three paired seeds. Replay matched fresh SISA, but every shard had to restart and test accuracy was 22.23 percentage points below single-model retraining. Fine-tuning was inconclusive. Ascent exceeded the allowed forget-accuracy gap. Both membership controls fell short of our threshold. I would next vary request location to test when checkpoint reuse actually saves time.

## Interview questions

1. **Why use fresh retraining?** It directly answers how the chosen training recipe behaves without the request. It still varies with initialization and sample order.
2. **Why use an unchanged control?** It measures the benefit of taking any action and checks whether an audit can detect the original signal.
3. **Why two references?** Shard size and probability averaging change predictions independently of deletion. Fresh SISA isolates replay error. RETRAIN measures the utility cost of choosing the ensemble.
4. **How is leakage from tuning prevented?** Only seed 0, validation utility and development-reference comparisons select settings. Primary and development deletion IDs are disjoint.
5. **What makes replay deterministic?** Fixed assignments, identical cumulative prefixes, saved optimizer and scheduler state, fixed random streams and deterministic Torch operations constrain the trajectory.
6. **What happens if a later deletion touches an earlier slice?** For a cumulative extension I would restore from before the earliest affected slice and exclude the union of all deletions. Sequential evidence is outside the current study.
7. **When can SISA be slower?** Broad requests can trigger almost complete retraining across shards. Multiple checkpoints, model loads and serial execution add overhead.
8. **What does regularized ascent optimize?** It minimizes negative forget cross-entropy with a quadratic penalty toward the original weights. Unstable gradients or excessive forgetting are possible.
9. **What can fine-tuning miss?** Retain gradients may leave information about a deleted example intact, especially if that example's features are rarely updated.
10. **Why match audit classes?** A score might predict class difficulty. Within-class matching removes a simple class-mix difference.
11. **What does a signed AUC below 0.5 mean?** The prespecified ranking reverses. Deleted points may be unusually difficult, which still allows discrimination.
12. **Why inspect low FPR?** A seemingly useful global ranking may fail at strict operating points. Few negatives make extreme rates unreliable.
13. **Why keep thresholds fixed?** Choosing them on evaluation examples overstates performance. A frozen control threshold also exposes score shifts after updating.
14. **Why bootstrap paired rows?** All methods score the same examples. Reusing resampled indices preserves covariance in differences.
15. **What uncertainty does that miss?** New training runs and new deletion requests. Seed intervals address the first source, while this design conditions on one request.
16. **Why use equivalence bounds?** Failure to detect a difference can reflect low power. Requiring the interval inside the margin tests whether practically large differences are excluded.
17. **How do you handle corrupted artifacts?** Validate state hashes, retain older versions, repair damaged boundaries and reject incompatible completed results. The importer accepts only an allowlisted result schema.
18. **Can this certify removal?** No. The observer and scores are limited, and pre-deletion checkpoints still exist for research recovery.

## Résumé bullets

- Built and validated a CIFAR-10 deletion benchmark on a Tesla T4 with a frozen 2,250-image request, three paired seeds and matched single-model and ensemble references.
- Reproduced fresh SISA probabilities across all three seeds and measured 47.25 s for replay versus 47.21 s for rebuilding when every first slice was affected.
- Implemented three class-matched membership scores with paired bootstrap intervals and identified control AUC gaps of 0.0182 and 0.0025 below a prespecified 0.03 threshold.

See the [seed-level audit](../results/full/AUDIT.md), [metrics](../results/full/metrics.csv), [run identifiers](../results/full/provenance.json) and [verification report](FINAL_AUDIT.md). The evidence does not support a claim of certified removal or improved privacy.
