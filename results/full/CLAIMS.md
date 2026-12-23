# Résumé bullets supported by the full run

- Built a CIFAR-10 unlearning benchmark covering a fixed 2,250-image deletion, three paired training seeds, seven model records per seed and two membership audits.
- Verified SISA replay against fresh SISA within 1e-6 on 3/3 seeds and measured mean deletion costs of 47.25 s for replay and 47.21 s for rebuilding.
- Evaluated three membership scores with paired bootstrap intervals and measured control gaps of +0.0182 and +0.0025 AUC against a prespecified 0.03 threshold.

The last two gaps use the primary negative-loss score for the single model and the ensemble. No formal privacy or deletion guarantee follows from this benchmark.

Sources include the [seed-level audit](AUDIT.md), [metrics](metrics.csv) and [run IDs](provenance.json).
