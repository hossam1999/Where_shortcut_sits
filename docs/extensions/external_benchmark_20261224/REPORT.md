# A85 report — train on ISIC 2019, test on four other collections (2026-12-24)

**T5 is below the best published mean on this benchmark (0.805 against 0.858). P1 fails. P2 passes: the method improved transfer to new collections, compared with a plain classifier on the same encoder.**

By section 6 of the protocol this gives one sentence in the limitations and one supplementary table with all four collections. Nothing goes into the abstract.

## 1. AUROC (%) of all methods
| Classifier | Derm7pt-D | Derm7pt-C | PAD | PH2 | Mean |
|---|---|---|---|---|---|
| T5, PanDerm-L | 83.85 | 71.03 | 77.49 | 89.52 | 80.47 |
| T4, PanDerm-L | **84.56** | 69.99 | 79.21 | 88.25 | 80.50 |
| RW-all, PanDerm-L | 82.39 | 69.61 | 74.57 | 86.08 | 78.16 |
| N0, PanDerm-L | 81.79 | 67.78 | 72.22 | 85.69 | 76.87 |
| T5, ViT-B/16 (ImageNet) | 79.77 | 65.13 | 80.13 | 92.06 | 79.28 |
| T4, ViT-B/16 (ImageNet) | 82.04 | 63.89 | 78.93 | 92.98 | 79.46 |
| RW-all, ViT-B/16 (ImageNet) | 81.51 | 64.70 | 78.16 | 89.73 | 78.53 |
| N0, ViT-B/16 (ImageNet) | 80.09 | 62.91 | 75.18 | 90.12 | 77.08 |
| ERM (published) | 81.42 | 69.81 | 77.96 | 91.50 | 80.17 |
| DRO (published) | 82.55 | 72.86 | 80.02 | 84.97 | 80.10 |
| MMLD (published) | 79.60 | 69.00 | 88.80 | 81.30 | 79.68 |
| DoPrompt (published) | 82.38 | 71.61 | 83.81 | 91.33 | 82.06 |
| SelfReg (published) | 82.49 | 74.82 | 79.93 | 91.03 | 82.07 |
| EPVT (published) | 83.25 | 74.52 | 87.41 | 92.53 | 84.43 |
| PLDG (published) | 83.69 | 72.03 | **89.92** | 89.09 | 83.68 |
| APDG (published) | 83.89 | **78.34** | 87.55 | **93.28** | **85.77** |

Bold: highest value of the column.  Published values: Table 1 of APDG (MICCAI 2026); other encoder and training.

- **Published methods higher than T5 (PanDerm-L):** Derm7pt-D: APDG. Derm7pt-C: DRO, DoPrompt, SelfReg, EPVT, PLDG, APDG. PAD: all eight. PH2: ERM, DoPrompt, SelfReg, EPVT, APDG. Mean: DoPrompt, SelfReg, EPVT, PLDG, APDG.
- T4 on PanDerm-L has the highest value on Derm7pt-D, 0.7 points above APDG. The published value has no interval, and this comparison is only descriptive.
- DoPrompt's published mean (82.06) is not the mean of its four values (82.28). It is kept as registered.

## 2. Primary tests (97.5 % intervals, 10,000 valid draws)
| Test | Estimate | Interval | Result |
|---|---|---|---|
| P1: mean of T5 (PanDerm-L) - 0.8577 | -0.053 | [-0.085, -0.024] | **fail** |
| P2: T5 - N0, both PanDerm-L, mean | +0.036 | [0.019, 0.054] | **pass** |

- **Wording (section 5):** "below the best published mean" and "The method improved transfer to new collections".
- **Check:** with both images of a Derm7pt case drawn together, P1 is [-0.087, -0.022] and P2 is [0.019, 0.054]. The results are the same.

## 3. Method or encoder? (descriptive, 95 %)
| Difference of the means | PanDerm-L | ViT-B/16 |
|---|---|---|
| T5 - N0 | +0.036 [0.021, 0.052] | +0.022 [0.003, 0.042] |
| T5 - RW-all | +0.023 [0.009, 0.038] | +0.008 [-0.009, 0.026] |
| T5 - T4 | -0.000 [-0.016, 0.016] | -0.002 [-0.014, 0.011] |

- **The plain classifier does not do as well as T5** (0.769 against 0.805), and no classifier of ours reaches 0.8577.
- **The encoder gives no advantage here:** the plain classifier has 0.769 on PanDerm-L and 0.771 on ViT-B/16. T5 has 0.805 and 0.793.
- **T5 on ViT-B/16** has 0.793, 0.065 [0.040, 0.092] below 0.8577.
- **T5 and T4 are equal.** The gain over N0 is therefore not evidence for what T5 adds to T4 (the weights and the lesion crop).
- T5 - N0 on PanDerm-L is positive on every collection; the interval includes 0 on PH2 (+0.038 [-0.001, 0.082]).

## 4. Checks
- **Near-duplicates** (perceptual hash, distance 8 or less, against 20,599 ISIC 2019 images): Derm7pt-D 106, Derm7pt-C 57, PAD 108, PH2 27. The closest pairs, looked at without labels, show different lesions, so the rule seems to find look-alikes and not copies. Without the flagged images T5 has a mean of 0.812, N0 0.776 and T5 - N0 +0.036 [0.019, 0.053]. The conclusions do not change.
- **Images without a lesion mask:** 3, all Derm7pt-C. Their crop is the whole image.
- **Counts:** Derm7pt-C has 838 of 839 images; `nbl051` is missing from the copy of the official release. The other three are complete: 872, 531 and 200. Melanomas: 252, 247, 52 and 40.
- **Reproduction:** A84's T5 (ISIC 2019, bias 1, split 1) was fitted again with identical weights and scores.
- `choices.json` (sha256 `cdf9f5c7…`) was on the remote at 09:42:18 UTC. The four start markers are from 09:42:37 to 09:43:04. No label was read before them, and nothing was changed after them.

## 5. Accuracy at a threshold (mean of the four collections)
| Classifier, PanDerm-L | Balanced accuracy at 0.5 | Sensitivity at 0.5 | Balanced accuracy, validation threshold | Sensitivity, validation threshold |
|---|---|---|---|---|
| T5 | 0.664 | 0.380 | 0.717 | 0.633 |
| T4 | 0.664 | 0.365 | 0.707 | 0.517 |
| N0 | 0.674 | 0.432 | 0.680 | 0.532 |

At 0.5, T5 misses most melanomas and is not better than N0. All measures, collections and intervals are in `measures.csv`.

## 6. Limits
- The published methods train the whole encoder on ISIC 2019; ours is frozen and only a linear layer is fitted. The published values have no paired predictions, and their own spread is not included.
- The benchmark measures transfer to new collections, not resistance to artifacts.
- T5 on PanDerm-L and N0 on both encoders chose the largest C of the registered grid.
- Our classifiers were fitted on the 11,955 of 12,343 training images on which the disc can be placed.
- PAD-UFES-20 has 52 melanomas and PH2 40, so single collections are uncertain.
- PAD-UFES-20 is new for these models but not for the design of the method (protocol, section 7).
- **PH2** came from an unofficial Kaggle copy named by the author (`athina123/ph2dataset`), because the official link is dead. It states no licence, and it could not be compared with the official file.

## 7. Deviations
- None from the registered tests, settings or lists. The choices that the protocol left open are in `STATUS.md`, written before any fit.
- PH2's per-image predictions are not committed (its terms forbid redistribution); its bootstrap draws are, so all tables can be rebuilt.
- Images of Derm7pt and PAD-UFES-20 have neutral numbers in a private random order.

## 8. Suggested sentence for the limitations
"Trained on ISIC 2019 and tested on four other collections, T5 improved the mean AUROC over a plain classifier on the same encoder (0.805 against 0.769), but it stayed below the best published mean (0.858), and T4 did as well as T5 (Supplementary Table X)."
