# UnlearnLab audit · full

CIFAR-10, conditional on a single fixed request.

Model **smallcnn**. Primary request **random5** (2,250 of 45,000). Timing probes are separate.

Run IDs a0de66824c88433eaed2f9e514ca2849, 39dd61a0fc4e4acf98f604f2dc5a1d18, f3eafd1b98f6443ebd39ec23c0bafba5

## Seed 1

Request digest `ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5`

| Method | Reference | Retain | Forget | Test | Forget AUC | Δ AUC | JS forget | Deletion s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ascent | retrain | 0.85717 | 0.86756 | 0.8229 | 0.51384 | 0.016649 | 0.021199 | 0.40008 |
| finetune | retrain | 0.85233 | 0.85156 | 0.8206 | 0.51094 | 0.013749 | 0.024463 | 2.775 |
| original | retrain | 0.85712 | 0.86622 | 0.8225 | 0.51368 | 0.016488 | 0.021329 | 0 |
| retrain | retrain | 0.85488 | 0.83467 | 0.8212 | 0.49719 | 0 | 0 | 69.428 |
| sisa_after | sisa_fresh | 0.60484 | 0.6 | 0.599 | 0.49738 | 0 | 0 | 47.368 |
| sisa_before | sisa_fresh | 0.59174 | 0.592 | 0.5867 | 0.49999 | 0.0026056 | 0.0029132 | 0 |
| sisa_fresh | sisa_fresh | 0.60484 | 0.6 | 0.599 | 0.49738 | 0 | 0 | 47.324 |

- 1 deletions took 7.7226 s across 1 shards. 64791 examples processed.
- 10 deletions took 38.127 s across 4 shards. 313083 examples processed.
- 100 deletions took 49.462 s across 5 shards. 404130 examples processed.
## Seed 2

Request digest `ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5`

| Method | Reference | Retain | Forget | Test | Forget AUC | Δ AUC | JS forget | Deletion s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ascent | retrain | 0.85609 | 0.86444 | 0.822 | 0.51677 | 0.02059 | 0.02268 | 0.44258 |
| finetune | retrain | 0.84784 | 0.85244 | 0.8131 | 0.51403 | 0.017853 | 0.026526 | 2.8394 |
| original | retrain | 0.85651 | 0.86356 | 0.8213 | 0.5164 | 0.020216 | 0.02218 | 0 |
| retrain | retrain | 0.85254 | 0.83244 | 0.8203 | 0.49618 | 0 | 0 | 69.332 |
| sisa_after | sisa_fresh | 0.60108 | 0.59467 | 0.5971 | 0.49653 | 0 | 0 | 47.281 |
| sisa_before | sisa_fresh | 0.59722 | 0.59378 | 0.5968 | 0.49986 | 0.003336 | 0.002161 | 0 |
| sisa_fresh | sisa_fresh | 0.60108 | 0.59467 | 0.5971 | 0.49653 | 0 | 0 | 47.231 |

- 1 deletions took 7.6394 s across 1 shards. 64791 examples processed.
- 10 deletions took 38.276 s across 4 shards. 313083 examples processed.
- 100 deletions took 49.663 s across 5 shards. 404130 examples processed.
## Seed 3

Request digest `ac6ea7a005630263ee6ffb57d2f9b3c8c3b8deed384233995712ef8ad5f633f5`

| Method | Reference | Retain | Forget | Test | Forget AUC | Δ AUC | JS forget | Deletion s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ascent | retrain | 0.85942 | 0.87378 | 0.8244 | 0.51216 | 0.018015 | 0.020625 | 0.4206 |
| finetune | retrain | 0.85345 | 0.86222 | 0.8214 | 0.50932 | 0.015174 | 0.023314 | 2.7978 |
| original | retrain | 0.85991 | 0.87111 | 0.8259 | 0.51201 | 0.017863 | 0.02016 | 0 |
| retrain | retrain | 0.85502 | 0.83911 | 0.8219 | 0.49415 | 0 | 0 | 69.394 |
| sisa_after | sisa_fresh | 0.60676 | 0.60133 | 0.6004 | 0.49777 | 0 | 0 | 47.1 |
| sisa_before | sisa_fresh | 0.59822 | 0.59778 | 0.5934 | 0.49946 | 0.0016954 | 0.0024633 | 0 |
| sisa_fresh | sisa_fresh | 0.60676 | 0.60133 | 0.6004 | 0.49777 | 0 | 0 | 47.08 |

- 1 deletions took 7.8115 s across 1 shards. 64791 examples processed.
- 10 deletions took 37.895 s across 4 shards. 313083 examples processed.
- 100 deletions took 49.542 s across 5 shards. 404130 examples processed.

## Between-seed estimates

Values show mean and 95% t interval. N/A indicates insufficient seeds or an undefined ratio.

| Method | n | Δ forget | Δ test | Δ AUC | Decision | Privacy |
|---|---:|---|---|---|---|---|
| ascent | 3 | 0.033185 [0.029812, 0.036558] | 0.0019667 [0.00081929, 0.003114] | 0.018418 [0.013447, 0.02339] | DOES NOT MEET CRITERIA | UNINFORMATIVE |
| finetune | 3 | 0.02 [0.012272, 0.027728] | -0.0027667 [-0.012305, 0.0067717] | 0.015592 [0.010417, 0.020767] | INCONCLUSIVE | UNINFORMATIVE |
| original | 3 | 0.031556 [0.030451, 0.03266] | 0.0021 [-0.0020045, 0.0062045] | 0.018189 [0.013506, 0.022873] | DOES NOT MEET CRITERIA | UNINFORMATIVE |
| retrain | 3 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | N/A | N/A |
| sisa_after | 3 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | INCONCLUSIVE | UNINFORMATIVE |
| sisa_before | 3 | -0.0041481 [-0.013072, 0.0047759] | -0.0065333 [-0.021472, 0.0084053] | 0.0025457 [0.00050387, 0.0045875] | INCONCLUSIVE | UNINFORMATIVE |
| sisa_fresh | 3 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | N/A | N/A |

## Variation across reference seeds

These pairs share models. Values are descriptive JS divergences in nats.

- retrain seeds [1, 2] · forget 0.023831 · test 0.023312
- sisa_fresh seeds [1, 2] · forget 0.0035417 · test 0.0036804
- retrain seeds [1, 3] · forget 0.022286 · test 0.022114
- sisa_fresh seeds [1, 3] · forget 0.0028319 · test 0.0029976
- retrain seeds [2, 3] · forget 0.021033 · test 0.021797
- sisa_fresh seeds [2, 3] · forget 0.0027013 · test 0.0027468

## Equivalence checks

| Method | Forget 90% | Test lower 95% | AUC 90% | Control AUC gap 95% | Mean failures | Interval failures |
|---|---|---:|---|---|---|---|
| ascent | 0.030896 to 0.035474 | 0.001188 | 0.015044 to 0.021792 | 0.013506 to 0.022873 | forget | forget |
| finetune | 0.014755 to 0.025245 | -0.0092399 | 0.01208 to 0.019104 | 0.013506 to 0.022873 | None | None |
| original | 0.030806 to 0.032305 | -0.00068549 | 0.015011 to 0.021368 | 0.013506 to 0.022873 | forget | forget |
| sisa_after | 0 to 0 | 0 | 0 to 0 | 0.00050387 to 0.0045875 | None | None |
| sisa_before | -0.010204 to 0.0019081 | -0.016671 | 0.00116 to 0.0039313 | 0.00050387 to 0.0045875 | None | None |

Seed 1 SISA replay absolute error 0. Agreement within tolerance True. Against single-model RETRAIN, held-out change -0.2222 and measured speedup 1.4657×.

Seed 2 SISA replay absolute error 0. Agreement within tolerance True. Against single-model RETRAIN, held-out change -0.2232 and measured speedup 1.4664×.

Seed 3 SISA replay absolute error 0. Agreement within tolerance True. Against single-model RETRAIN, held-out change -0.2215 and measured speedup 1.4733×.

## Pilot estimates

| Architecture | Epoch s | Shard s | GPU hours | Storage GiB | Fits |
|---|---:|---:|---:|---:|---|
| resnet18 | 42.259 | 9.2308 | 15.372 | 25.276 | False |
| smallcnn | 4.7015 | 1.131 | 1.0255 | 1.1912 | True |

## Interpretation

Higher negative loss predicts membership. Below-chance AUC may mean reversed leakage. A weak control cannot certify forgetting. Reference variation pairs are dependent. Read individual intervals and raw counts in evidence.json.gz after decompression. Memory is unavailable on CPU and zero-time controls have no speedup. The benchmark retains historical checkpoints and makes no compliance or erasure guarantee.
