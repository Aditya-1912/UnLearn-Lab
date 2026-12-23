# UnlearnLab audit · smoke

Synthetic software validation only. No empirical claims.

Model **tiny**. Request **all**.

Run IDs 82f7ac072f1b4493b35f3a0b00029937

## Seed 0

Request digest `dc8fb30fb08f841014a3906fc4a03a13258e772185b2bd6d83e21f75086ab060`

| Method | Reference | Retain | Forget | Test | Forget AUC | Δ AUC | JS forget | Deletion s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ascent | retrain | 0.1193 | 0.13333 | 0.093333 | 0.61333 | 0.022222 | 0.00018279 | 0.011229 |
| finetune | retrain | 0.1193 | 0.13333 | 0.093333 | 0.61333 | 0.022222 | 0.00018243 | 0.0095597 |
| original | retrain | 0.1193 | 0.13333 | 0.093333 | 0.61333 | 0.022222 | 0.00018281 | 0 |
| retrain | retrain | 0.12982 | 0.13333 | 0.086667 | 0.59111 | 0 | 0 | 0.071349 |
| sisa_after | sisa_fresh | 0.077193 | 0.2 | 0.1 | 0.55111 | 0 | 0 | 0.5481 |
| sisa_before | sisa_fresh | 0.073684 | 0.2 | 0.10667 | 0.52444 | -0.026667 | 6.5526e-06 | 0 |
| sisa_fresh | sisa_fresh | 0.077193 | 0.2 | 0.1 | 0.55111 | 0 | 0 | 0.61647 |

- 1 deletions took 0.062087 s across 1 shards. 108 examples processed.
- 10 deletions took 0.36725 s across 5 shards. 817 examples processed.
- 100 deletions took 0.39034 s across 5 shards. 665 examples processed.

## Between-seed estimates

Values show mean and 95% t interval. N/A indicates insufficient seeds or an undefined ratio.

| Method | n | Δ forget | Δ test | Δ AUC | Decision | Privacy |
|---|---:|---|---|---|---|---|
| ascent | 1 | 0 [N/A] | 0.0066667 [N/A] | 0.022222 [N/A] | N/A | N/A |
| finetune | 1 | 0 [N/A] | 0.0066667 [N/A] | 0.022222 [N/A] | N/A | N/A |
| original | 1 | 0 [N/A] | 0.0066667 [N/A] | 0.022222 [N/A] | N/A | N/A |
| retrain | 1 | 0 [N/A] | 0 [N/A] | 0 [N/A] | N/A | N/A |
| sisa_after | 1 | 0 [N/A] | 0 [N/A] | 0 [N/A] | N/A | N/A |
| sisa_before | 1 | 0 [N/A] | 0.0066667 [N/A] | -0.026667 [N/A] | N/A | N/A |
| sisa_fresh | 1 | 0 [N/A] | 0 [N/A] | 0 [N/A] | N/A | N/A |

Seed 0 SISA replay absolute error 0. Agreement within tolerance True. Against single-model RETRAIN, held-out change 0.013333 and measured speedup 0.13018×.

## Interpretation

Higher negative loss predicts membership. Below-chance AUC may mean reversed leakage. A weak control cannot certify forgetting. Reference variation pairs are dependent. Read individual intervals and raw counts in evidence.json. Memory is unavailable on CPU and zero-time controls have no speedup. The benchmark retains historical checkpoints and makes no compliance or erasure guarantee.
