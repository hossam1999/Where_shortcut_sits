# P6b — our arms vs PLDG's **published** trap-set values (A50; descriptive)

**PLDG: published value, not reproduced** (P6b runs deferred, A50). Published values derived from PLDG Fig. 8 (bias 1 0.714, bias 0.9 0.786; ±≈0.005 digitisation). **No verdict ("beaten") is claimed.** Arm c (U-MtE) is the information-matched comparison (label-free like PLDG, A45); arms a, b, d use artifact labels at training time, which PLDG does not use.

Per-image scores: `results/replication/epvt/arms/scores_test_bias1_0.9.csv.gz` (unchanged). AUROC = mean over the arm's runs (arm a: 5 heads, one per EPVT seed; b, c, d: one run). 95 % CI: image bootstrap, 10,000 replicates, one Poisson(1) weight per test image shared by the runs, runs fixed. `scripts/replication/p6b_published_comparison.py`.

Benchmark check (A50): our ERM vs the ERM curve PLDG reprints — bias 1 0.668 vs 0.653, bias 0.9 0.762 vs 0.762.

## Bias 1 (test_bias_1_1, 6,181 images; PLDG published 0.714)

| method | runs | test AUROC [95 % CI] | − published [95 % CI] | CI above published? |
|---|---|---|---|---|
| a: mask_cmc on EPVT's features (labelled) | 5 | 0.758 [0.743, 0.772] | +0.044 [+0.029, +0.058] | yes |
| b: DINOv2 + mask_cmc (labelled) | 1 | 0.782 [0.767, 0.797] | +0.068 [+0.053, +0.083] | yes |
| c: U-MtE (label-free; information-matched, A45) | 1 | 0.625 [0.607, 0.643] | -0.089 [-0.107, -0.071] | no |
| d: EfficientNet-B0 + mask_cmc (labelled) | 1 | 0.718 [0.701, 0.736] | +0.004 [-0.013, +0.022] | no |
| our EPVT (context) | 5 | 0.696 [0.681, 0.712] | -0.018 [-0.033, -0.002] | no |
| our ERM (context) | 5 | 0.668 [0.652, 0.684] | -0.046 [-0.062, -0.030] | no |

## Bias 0.9 (test_bias_0.9_1, 6,154 images; PLDG published 0.786)

| method | runs | test AUROC [95 % CI] | − published [95 % CI] | CI above published? |
|---|---|---|---|---|
| a: mask_cmc on EPVT's features (labelled) | 5 | 0.795 [0.781, 0.810] | +0.009 [-0.005, +0.024] | no |
| b: DINOv2 + mask_cmc (labelled) | 1 | 0.806 [0.792, 0.820] | +0.020 [+0.006, +0.034] | yes |
| c: U-MtE (label-free; information-matched, A45) | 1 | 0.687 [0.670, 0.703] | -0.099 [-0.116, -0.083] | no |
| d: EfficientNet-B0 + mask_cmc (labelled) | 1 | 0.754 [0.737, 0.770] | -0.032 [-0.049, -0.016] | no |
| our EPVT (context) | 5 | 0.775 [0.761, 0.789] | -0.011 [-0.025, +0.003] | no |
| our ERM (context) | 5 | 0.762 [0.747, 0.776] | -0.024 [-0.039, -0.010] | no |

The CI covers test-image sampling only; it does not include the ±≈0.005 digitisation uncertainty of the published value, PLDG's own seed spread, or (for arms b, c, d) training-seed variance.
