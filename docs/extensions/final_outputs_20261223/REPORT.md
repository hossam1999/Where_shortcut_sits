# A80 — Final outputs for the manuscript (FINALOUT-20261223-v1)

Every row is "*": descriptive only, no test, no verdict. Protocol: `PROTOCOL.md`; log: `STATUS.md`. No earlier study was refitted, tuned or changed. Brackets are 95 % intervals.

- **Nine diagnoses: all three models were reproduced** at their frozen settings.
- **Primary contrasts of A74 to A79: all 45 numbers were recomputed** from the committed predictions and equal the reports.
- **MSKCC's positive class is not melanoma alone.** Reports A74 and A76 call it "melanoma"; the word must be changed in the paper (see "Findings").

## Where everything is
`P` = `results/predictions/`, `F` = `results/extensions/final_outputs_20261223/`. Every folder has a README. `F/manifest.json` holds the sha256 of every file.

| Part | Output | File |
|---|---|---|
| 1 | per-image predictions of A74 to A79, 952,973 rows | `P/A7*/*.csv.gz`, `P/manifest.json` |
| 1 | validation scores of the same classifiers (added, because Part 3 needs them; same allowed columns) | `P/validation/` |
| 1 | primary contrasts recomputed from the committed files | `P/recomputed_primary_contrasts.csv` |
| 1 | hashes of the classifiers (74 MB, above the 20 MB limit, so not committed) | `P/classifier_hashes.json` |
| 2 | nine diagnoses: measures and paired differences with intervals | `F/nine_class/measures.csv` |
| 2 | the same per split; acceptance check | `F/nine_class/per_split.csv`, `F/nine_class/acceptance.json` |
| 2 | confusion matrices, raw and by row | `F/nine_class/confusion_matrices.csv` |
| 2 | disc inside and outside | `F/nine_class/disc_test.csv` |
| 2 | per-image probabilities of the nine-class models, 46,503 rows | `P/A80_nine_class/` |
| 3 | accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV at two thresholds | `F/binary/measures.csv`, `F/binary/thresholds.csv` |
| 3 | ROC and precision-recall curves | `F/binary/curves.csv.gz` |
| 3 | calibration, HIBA and MSKCC | `F/binary/calibration.csv`, `F/binary/calibration_bins.csv` |
| 4 | 24 example photographs, 120 PNG, with scores, licence and attribution | `F/examples/`, `F/examples/examples.csv` |
| 5 | test populations | `F/population/counts.csv`, `F/population/distributions.csv` |
| all | code, tests | `scripts/replication/extensions/final_outputs/`, `tests/extensions/final_outputs/` |

## Nine diagnoses (BCN20000)
R0 is the PanDerm-L linear probe; WZ uses the whole image and the lesion crop, unmodified training images; T4-9-Z adds disc copies, erasure and the pair term.

| | Model | Accuracy | Balanced accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| **Lesion-disjoint**, mean of five | R0 | 0.663 [0.639, 0.687] | 0.412 [0.378, 0.468] | 0.651 [0.626, 0.675] | 0.435 [0.384, 0.473] |
| | WZ | 0.693 [0.668, 0.718] | 0.428 [0.401, 0.477] | 0.679 [0.652, 0.704] | 0.454 [0.411, 0.489] |
| | T4-9-Z | 0.691 [0.667, 0.715] | 0.433 [0.406, 0.490] | 0.677 [0.652, 0.702] | 0.461 [0.416, 0.504] |
| **Released split** | R0 | 0.769 [0.743, 0.794] | 0.658 [0.608, 0.706] | 0.764 [0.737, 0.790] | 0.687 [0.632, 0.729] |
| | WZ | 0.850 [0.829, 0.871] | 0.768 [0.709, 0.818] | 0.850 [0.828, 0.871] | 0.789 [0.733, 0.826] |
| | T4-9-Z | 0.858 [0.837, 0.878] | 0.777 [0.726, 0.823] | 0.856 [0.835, 0.876] | 0.804 [0.752, 0.840] |

| Paired difference in accuracy | Lesion-disjoint | Released split |
|---|---|---|
| T4-9-Z − R0 | 0.028 [0.015, 0.041] | 0.089 [0.065, 0.112] |
| WZ − R0 | 0.030 [0.016, 0.045] | 0.081 [0.059, 0.104] |
| T4-9-Z − WZ | −0.003 [−0.010, 0.005] | 0.007 [−0.004, 0.018] |

- **On unmodified images T4-9-Z and WZ are not separated.** The gain over the probe comes with WZ already.
- **The released split is easier for a known reason:** 1,123 of its 1,242 test images show a lesion that is also in training. Use the lesion-disjoint row for performance on new lesions.
- **Balanced accuracy is far below accuracy** because rare diagnoses are often missed. T4-9-Z's lesion-disjoint recall: melanoma 0.696 [0.622, 0.758], nevus 0.805, basal cell carcinoma 0.810, but solar lentigo 0.145 and dermatofibroma 0.095.

**With the disc** (lesion-disjoint, 6,039 images where both positions are possible, reversed test). Loss = unmodified − disc.

| | Accuracy, unmodified | Disc inside | Disc outside | Weighted F1 loss, inside | Weighted F1 loss, outside |
|---|---|---|---|---|---|
| WZ | 0.691 | 0.666 | 0.681 | 0.033 [0.009, 0.059] | 0.015 [−0.001, 0.031] |
| T4-9-Z | 0.689 | 0.684 | 0.689 | 0.005 [−0.002, 0.013] | 0.001 [−0.005, 0.007] |

With the disc inside, T4-9-Z − WZ is 0.027 [0.004, 0.049] in weighted F1 and 0.018 [−0.003, 0.041] in accuracy.

**Acceptance** (weighted F1, refitted against committed; limits 0.02 per split, 0.01 for the lesion-disjoint mean)

| Model | Largest difference in a split | Difference of the mean | Result |
|---|---|---|---|
| R0 | 0.0073 | 0.0010 | reproduced |
| WZ | 0.0141 | 0.0019 | reproduced |
| T4-9-Z | 0.0048 | 0.0005 | reproduced |

The refits are close, not identical: about 95 % of images get the same class from R0 as before. The lesion U-Net was retrained, and the image copies may differ from the earlier machine's (not confirmed).

## Accuracy on two classes: T4 on HIBA and MSKCC
All classifiers and conditions are in `F/binary/measures.csv`. "Validation" is the threshold with the best balanced accuracy on the validation folds.

| T4, unmodified images | Threshold | Accuracy | Balanced accuracy |
|---|---|---|---|
| HIBA | 0.5 | 0.891 [0.862, 0.913] | 0.714 [0.672, 0.753] |
| HIBA | validation | 0.831 [0.795, 0.859] | 0.811 [0.769, 0.844] |
| MSKCC | 0.5 | 0.736 [0.720, 0.751] | 0.689 [0.671, 0.706] |
| MSKCC | validation | 0.698 [0.682, 0.714] | 0.706 [0.689, 0.722] |

- **Accuracy alone misleads here.** In HIBA 84 % of images are negative, so a rule that never says melanoma reaches 0.842. Report balanced accuracy, or sensitivity with specificity, beside it.
- **Calibration** on unmodified images, Brier score: HIBA T4 0.082 [0.066, 0.100], probe 0.087 [0.070, 0.106]; MSKCC T4 0.177 [0.169, 0.185], probe 0.182 [0.174, 0.189]. Expected calibration error: 0.016 and 0.035 in HIBA, 0.033 and 0.017 in MSKCC.

## Findings to act on in the paper
1. **MSKCC labels.** The label is PanDerm's `binary_label`. Of 2,386 positives 1,194 are melanoma, 683 basal cell and 456 squamous cell carcinomas; 5 in situ melanomas carry label 0. The numbers of A74 and A76 stand, the class name does not. In HIBA all 193 positives are melanoma. The files of A74 and A76 were not changed.
2. **Hair examples.** Almost all ISIC 2019 hair images are CC-BY-NC, so few could be used and they may not be typical. In five of the six "hair outside" photographs the clearest dark marks are ruler ticks: the public hair masks may count some rulers as hair. This was not measured.
3. **Two MSKCC example melanomas** (ISIC_0021970, ISIC_0023427) show part of a red date stamp. It is in the public original.

## Deviations and choices
- Hair examples come from all hair images of A79's main-design test sets, not only the reversed sets, because no licensed "inside, melanoma" image exists there. Decided from licences, before any photograph was opened.
- An example melanoma also had to be a melanoma in ISIC's metadata (finding 1).
- The nine-class per-image predictions were added after the first version of this report, with the author's approval of 2026-12-23. All nine-class tables were rebuilt from the committed file and are equal.
- 7 of the 1,428 rows of Part 3 have no interval, because PPV is undefined in a split or in too many draws.
