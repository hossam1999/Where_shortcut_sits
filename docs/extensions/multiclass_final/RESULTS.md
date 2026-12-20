# Results (aggregate; all exploratory on reused BCN20000 test data)

Machine-readable sources: [`unified_comparison.csv`](../../../results/extensions/multiclass_final/unified_comparison.csv),
[`paired_differences.csv`](../../../results/extensions/multiclass_final/paired_differences.csv),
[`per_split.csv`](../../../results/extensions/multiclass_final/per_split.csv),
[`per_class.csv`](../../../results/extensions/multiclass_final/per_class.csv),
[`frozen_settings.csv`](../../../results/extensions/multiclass_final/frozen_settings.csv),
[`t4b9_validation_trials.csv`](../../../results/extensions/multiclass_final/t4b9_validation_trials.csv), and the per-study JSON.
Point values and arm intervals below come from the T4B9 evaluation, which scored all four arms on identical images
(released: lesion bootstrap, one split; lesion-disjoint: crossed re-split × lesion bootstrap over rs0–rs4; 10,000 draws, seed 20261220).
**T4-LP: closed at the validation screen** (no test values exist by design; see §9).

## 1. Unified comparison, arm means [95 % CI]

| Evaluation | Arm | Weighted F1 | Balanced accuracy | Weighted AUROC | Weighted AP |
|---|---|---|---|---|---|
| Released (leaky) | PanDerm-L probe | 0.7669 [0.7400, 0.7931] | 0.6467 [0.5995, 0.6942] | 0.9514 [0.9424, 0.9599] | 0.8417 [0.8193, 0.8669] |
| | v7L | 0.8140 [0.7911, 0.8373] | 0.7855 [0.7387, 0.8262] | 0.9684 [0.9614, 0.9747] | 0.8945 [0.8762, 0.9141] |
| | T4-9 | 0.8268 [0.8027, 0.8490] | 0.7522 [0.6920, 0.8023] | 0.9690 [0.9620, 0.9752] | 0.8974 [0.8794, 0.9168] |
| | T4-9b | 0.8233 [0.8002, 0.8458] | 0.8286 [0.7881, 0.8654] | 0.9669 [0.9599, 0.9733] | 0.8957 [0.8775, 0.9149] |
| | T4-LP | closed at validation screen | — | — | — |
| Lesion-disjoint (rs0–rs4) | PanDerm-L probe | 0.6517 [0.6267, 0.6758] | 0.4096 [0.3829, 0.4637] | 0.9010 [0.8882, 0.9127] | 0.7006 [0.6774, 0.7355] |
| | v7L | 0.6613 [0.6351, 0.6891] | 0.5302 [0.4607, 0.6104] | 0.9108 [0.8966, 0.9233] | 0.7366 [0.7092, 0.7719] |
| | T4-9 | 0.6662 [0.6394, 0.6924] | 0.4178 [0.3897, 0.4795] | 0.9092 [0.8940, 0.9224] | 0.7266 [0.7010, 0.7617] |
| | T4-9b | 0.6503 [0.6247, 0.6776] | 0.4873 [0.4541, 0.5487] | 0.9069 [0.8929, 0.9192] | 0.7218 [0.6974, 0.7560] |
| | T4-LP | closed at validation screen | — | — | — |

PanDerm's paper reports wF1 0.772 on the released split; no lesion-disjoint result exists in their paper.

## 2. Paired differences [95 % CI] (p); registered multiplicity-adjusted intervals where they exist

| Evaluation | Contrast | wF1 | BACC | AUROC | AP |
|---|---|---|---|---|---|
| Released | T4-9 − PanDerm (T4B, image-level kit bootstrap) | **+0.060** [0.038, 0.082]; adj 97.5 % [0.035, 0.085] | **+0.106** [0.045, 0.162] | **+0.018** [0.012, 0.023] | **+0.056** [0.040, 0.070] |
| Released | T4-9b − PanDerm | **+0.056** [0.033, 0.080] | **+0.182** [0.126, 0.237] | **+0.016** [0.010, 0.021] | **+0.054** [0.038, 0.068] |
| Released | T4-9b − v7L | +0.009 [−0.014, 0.033] (0.44) | **+0.043** [0.003, 0.089] (0.04) | −0.002 [−0.007, 0.004] | +0.001 [−0.015, 0.017] |
| Released | T4-9b − T4-9 | −0.004 [−0.018, 0.012] | **+0.076** [0.036, 0.127] | −0.002 [−0.004, −0.0002] (0.03) | −0.002 [−0.007, 0.003] |
| Disjoint | T4-9 − PanDerm (T4LS) | +0.0146 [0.0005, 0.0274] (0.043); **adj 97.5 % [−0.0018, 0.0292]** | +0.008 [−0.020, 0.040] | **+0.008** [0.002, 0.014] | **+0.026** [0.013, 0.038] |
| Disjoint | T4-9 − v7L (T4LS) | +0.005 [−0.022, 0.028]; adj [−0.026, 0.031] | **−0.112** [−0.174, −0.040] | −0.002 [−0.009, 0.006] | −0.010 [−0.029, 0.008] |
| Disjoint | T4-9b − PanDerm | −0.001 [−0.020, 0.020] (0.98) | **+0.078** [0.046, 0.115] | **+0.006** [0.001, 0.011] (0.02) | **+0.021** [0.009, 0.032] |
| Disjoint | T4-9b − v7L | −0.011 [−0.024, 0.002] (0.08) | −0.043 [−0.100, 0.027] | −0.004 [−0.009, 0.001] | **−0.015** [−0.027, −0.001] (0.03) |
| Disjoint | T4-9b − T4-9 | −0.016 [−0.037, 0.008] | **+0.070** [0.035, 0.108] | −0.002 [−0.007, 0.002] | −0.005 [−0.015, 0.006] |
| CBDebug ISIC splits (binary AUROC) | T4 − reproduced CBDebug (T4B) | **+0.193** [0.147, 0.239]; adj 97.5 % [0.140, 0.246] | — | — | — |

Bold = 95 % interval excludes 0. T4B9 registered one primary contrast per evaluation with 95 % intervals; no adjusted intervals
exist for T4-9b and none were computed for this document. All contrasts had 10,000 valid draws except T4B released secondary
metrics (9,991 valid; 9 undefined).

## 3. Per split, lesion-disjoint (all four metrics)

| Split | Metric | PanDerm | v7L | T4-9 | T4-9b |
|---|---|---|---|---|---|
| rs0 | wF1 | 0.666 | 0.670 | 0.689 | 0.663 |
| rs0 | BACC | 0.411 | 0.520 | 0.431 | 0.451 |
| rs0 | AUROC | 0.907 | 0.921 | 0.920 | 0.918 |
| rs0 | AP | 0.708 | 0.744 | 0.745 | 0.737 |
| rs1 | wF1 | 0.643 | 0.675 | 0.660 | 0.665 |
| rs1 | BACC | 0.410 | 0.613 | 0.399 | 0.517 |
| rs1 | AUROC | 0.908 | 0.919 | 0.915 | 0.913 |
| rs1 | AP | 0.726 | 0.772 | 0.750 | 0.748 |
| rs2 | wF1 | 0.650 | 0.644 | 0.662 | 0.630 |
| rs2 | BACC | 0.387 | 0.448 | 0.386 | 0.473 |
| rs2 | AUROC | 0.903 | 0.916 | 0.917 | 0.910 |
| rs2 | AP | 0.694 | 0.732 | 0.731 | 0.716 |
| rs3 | wF1 | 0.649 | 0.637 | 0.671 | 0.629 |
| rs3 | BACC | 0.397 | 0.441 | 0.429 | 0.490 |
| rs3 | AUROC | 0.895 | 0.895 | 0.903 | 0.897 |
| rs3 | AP | 0.686 | 0.696 | 0.707 | 0.696 |
| rs4 | wF1 | 0.651 | 0.681 | 0.650 | 0.664 |
| rs4 | BACC | 0.443 | 0.628 | 0.444 | 0.506 |
| rs4 | AUROC | 0.892 | 0.904 | 0.892 | 0.896 |
| rs4 | AP | 0.688 | 0.739 | 0.700 | 0.712 |

## 4. Per class, recall / F1 (mean over folds)

Lesion-disjoint:

| Class (BCN images) | PanDerm | v7L | T4-9 | T4-9b |
|---|---|---|---|---|
| melanoma (2857) | 0.675 / 0.668 | 0.670 / 0.676 | 0.699 / 0.680 | 0.675 / 0.680 |
| squamous cell carcinoma (431) | 0.287 / 0.329 | 0.416 / 0.369 | 0.277 / 0.345 | 0.435 / 0.357 |
| nevus (4206) | 0.795 / 0.767 | 0.721 / 0.759 | 0.794 / 0.770 | 0.722 / 0.755 |
| basal cell carcinoma (2809) | 0.772 / 0.731 | 0.692 / 0.722 | 0.804 / 0.754 | 0.662 / 0.704 |
| seborrheic keratosis (929) | 0.358 / 0.403 | 0.513 / 0.478 | 0.413 / 0.455 | 0.476 / 0.437 |
| actinic keratosis (737) | 0.388 / 0.416 | 0.493 / 0.429 | 0.398 / 0.432 | 0.463 / 0.410 |
| solar lentigo (209) | 0.116 / 0.141 | 0.298 / 0.228 | 0.136 / 0.174 | 0.298 / 0.232 |
| dermatofibroma (124) | 0.096 / 0.134 | 0.368 / 0.291 | 0.112 / 0.165 | 0.290 / 0.266 |
| vascular lesion (111) | 0.200 / 0.292 | 0.600 / 0.498 | 0.127 / 0.194 | 0.364 / 0.313 |

Released split:

| Class (BCN images) | PanDerm | v7L | T4-9 | T4-9b |
|---|---|---|---|---|
| melanoma (2857) | 0.738 / 0.759 | 0.807 / 0.813 | 0.807 / 0.836 | 0.804 / 0.827 |
| squamous cell carcinoma (431) | 0.382 / 0.426 | 0.735 / 0.725 | 0.794 / 0.794 | 0.882 / 0.750 |
| nevus (4206) | 0.876 / 0.847 | 0.853 / 0.872 | 0.895 / 0.869 | 0.853 / 0.866 |
| basal cell carcinoma (2809) | 0.842 / 0.805 | 0.845 / 0.832 | 0.880 / 0.850 | 0.824 / 0.836 |
| seborrheic keratosis (929) | 0.516 / 0.583 | 0.674 / 0.696 | 0.653 / 0.713 | 0.747 / 0.736 |
| actinic keratosis (737) | 0.673 / 0.638 | 0.673 / 0.592 | 0.600 / 0.606 | 0.727 / 0.640 |
| solar lentigo (209) | 0.409 / 0.514 | 0.636 / 0.609 | 0.636 / 0.683 | 0.773 / 0.708 |
| dermatofibroma (124) | 0.385 / 0.526 | 0.846 / 0.815 | 0.615 / 0.727 | 0.846 / 0.786 |
| vascular lesion (111) | 1.000 / 1.000 | 1.000 / 0.947 | 0.889 / 0.941 | 1.000 / 0.900 |

T4-9b raises balanced accuracy by about 0.07 over T4-9 on both evaluations, mainly through the three rarest classes.

## 5. Selection outcomes
T4-9 (validation wF1): rs0–rs4 (C, λ) = (3, 0.01), (3, 0.1), (3, 0.1), (3, 0.01), (30, 0.1); released (30, 0.01). All fits converged.
T4-9b: p = 1 in rs0, rs1, rs2, rs3 and released; p = 0.5 in rs4. All 108 fits converged. See `frozen_settings.csv`.

## 6. Decision-rule pilot (validation only) — STOP
Mean of five validation splits, wF1 / BACC: PanDerm 0.643 / 0.429 → with rule 0.643 / 0.437; v7L 0.657 / 0.557 → 0.654 / 0.561;
T4-9 0.668 / 0.445 → 0.666 / 0.454; T4-9b (existing, descriptive) 0.647 / 0.559.
Screen: wF1 +0.010 over T4-9 ✗ (−0.003); BACC +0.030 ✗ (+0.009); wF1 up in ≥ 4 splits ✗ (2); no split loss > 0.010 ✗ (rs4 −0.011);
beats same rule on PanDerm and v7L ✓; +0.025 over raw PanDerm ✗ (+0.022). T4-9 decisions changed 142, corrected 24, broken 64.
Melanoma recall 0.698 → 0.693 (flagged), SCC 0.324 → 0.324. Exploratory lesion-group bootstrap (rule held fixed): T4-9 rule − T4-9
wF1 −0.003 [−0.006, +0.001], BACC +0.009 [+0.001, +0.016]; vs v7L with rule BACC −0.107 [−0.130, −0.067] (reversal flagged).
Provenance: v7L refits reproduced E1's recorded validation score and C exactly in all five splits; T4-9 validation probabilities
reproduced the recorded validation wF1 exactly. Details: `decision_pilot/*.json`.

## 7. Duplicate and leakage audit (T4LS, descriptive, no exclusions)
No lesion or image crosses partitions in any re-split; the five test folds are disjoint. Pairs with different lesion IDs that
involve a test image, rs0–rs4: exact bytes 3/0/0/0/7; pHash ≤ 2: 19/14/18/15/27; feature cosine ≥ 0.99: 5/3/5/3/7
(`t4ls/audit.json`). Released split: 1,123 of 1,242 test images show a lesion also in training.

## 8. CBDebug benchmark detail (T4B)
T4 0.6903 vs reproduced CBDebug 0.4976 (mean of three seeds); per split T4 0.684 / 0.692 / 0.676 / 0.708 / 0.691; leave-one-split-out
differences +0.171 to +0.212; 975 unique test images (`t4b/cbd_table.json`).

## 9. T4-LP validation screen (T4LP-20261220-v1) — FAILED
Validation only, equal means of rs0–rs4 [wF1, BACC, AUROC, AP]: T4-9 [0.6683, 0.4450, 0.9091, 0.7261]; plain [0.6700, 0.4460, 0.9104, 0.7283];
presence [0.6701, 0.4434, 0.9104, 0.7287]; location [0.6689, 0.4397, 0.9104, 0.7286]. Conditions: wF1 gain ≥ 0.005 ✗; up in ≥ 3 splits ✓;
BACC loss ≤ 0.005 ✗; ranking losses ≤ 0.002 ✓; ahead of plain ✗; ahead of presence ✗. Every prototype had positive split-half
reliability (medians 0.90 presence, 0.97 location); the location arm changed 32–60 validation decisions per split versus T4-9 with
fixed ≈ broken. No BCN test evaluation was opened. Per-split values: `t4lp/screen.json`.
