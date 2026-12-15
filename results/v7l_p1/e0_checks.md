# E0 checks (before any P1 fit)

**All passed: True**

| check | passed |
|---|---|
| lesion_overlaps | True |
| n_images_12413_unique | True |
| features_aligned_finite | True |
| evaluator_reproduces_P26_saved | True |
| refit_probe_within_0.01_of_P26 | True |

## Lesion overlaps

| split | n train / val / test | lesions train∩test | train∩val | val∩test | test images whose lesion is in train |
|---|---|---|---|---|---|
| released | 9930 / 1241 / 1242 | 915 | 941 | 309 | 1123 |
| rs0 | 9931 / 1241 / 1241 | 0 | 0 | 0 | 0 |
| rs1 | 9930 / 1242 / 1241 | 0 | 0 | 0 | 0 |
| rs2 | 9929 / 1242 / 1242 | 0 | 0 | 0 | 0 |
| rs3 | 9930 / 1241 / 1242 | 0 | 0 | 0 | 0 |
| rs4 | 9930 / 1242 / 1241 | 0 | 0 | 0 | 0 |

## Flags passing the ≥ 3 rule (training set)

| split | flags |
|---|---|
| released | mvig_any |
| rs0 | mvig_any |
| rs1 | mvig_any |
| rs2 | mvig_any |
| rs3 | mvig_any |
| rs4 | mvig_any |

Images without an ISIC 2019 artifact-flag row (set to 0, as P26): 0

## Evaluator table (released test, 1,242 images)

| source                                            |   their_wf1 |   their_bacc |   their_auroc_ovo_macro |   their_aupr_macro |    wf1 |   auroc_ovr_weighted |   auroc_ovr_macro |   aupr_weighted |
|:--------------------------------------------------|------------:|-------------:|------------------------:|-------------------:|-------:|---------------------:|------------------:|----------------:|
| P26 saved predictions (their linear_eval.py)      |      0.7669 |       0.6467 |                  0.9562 |             0.7514 | 0.7669 |               0.9514 |            0.9646 |          0.8417 |
| R0 refitted on the new LP features (this machine) |      0.7669 |       0.6467 |                  0.9562 |             0.7514 | 0.7669 |               0.9514 |            0.9646 |          0.8417 |

P26 README: W-F1 0.767, AUROC (their ovo macro) 0.956, BACC 0.647, AUPR (their macro) 0.751 / weighted 0.842, weighted AUROC 0.951. Refit − P26: their_wf1 +0.0000, their_auroc_ovo_macro +0.0000, their_bacc +0.0000, their_aupr_macro -0.0001, auroc_ovr_weighted +0.0000, aupr_weighted -0.0000; max |Δp| = 0.0059.

## Feature files

| file | shape | dtype | SHA-256 |
|---|---|---|---|
| lp.npy | [12413, 1024] | float32 | `1be7e6f57c957fa4ff3c21d92e14eb1d30fe804a5e0b37f33da7cc8d4dc06c4d` |
| v7.npy | [12413, 4096] | float16 | `70b564391e2bfaaadf15bfe4c718ce6849967c1d13169f2a4cdcf1cc2f269b4b` |
| feature_order.csv | 12413 |  | `9551d2fc0980e18590a40f718615af4875f1f872de6ac0bc5148d6a2cd9f2194` |

Class counts per set: `e0_class_counts.csv`; flag counts per class × set: `e0_flag_counts.csv`; manifest: `e0_manifest.csv.gz`.
