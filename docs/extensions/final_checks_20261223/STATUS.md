# A83 final checks: status

All times are UTC. Every row of this study is "*".

- 2026-12-23 18:41 — **Inventory, reproduction, tests, features done. No fit and no score exists yet.**
  - Reused files: all hashes equal those frozen by A74, A77, A79 and A81 (`inventory.json`). Committed numbers reproduced from `results/predictions/`: A74 (HIBA), A79, A75, A77; 31 numbers, largest difference below 1e-9.
  - Tests: 15 of 15 pass. They found one fault before any use: after the cut, rescaling lifted large weights above the limit again. Corrected.
  - New features: PanDerm-L, whole view, HIBA clean / disc inside / disc outside, 1,219 images each; hashes in `features.json`. The features change exactly where the disc is at least partly inside the encoder's centre crop: 1,206 images with the disc inside the lesion, 782 with the disc outside. For 437 of 1,219 images the outside disc is cropped away completely, so the whole-image classifier never sees it. This is A74's known crop limit; the visible-disc rows are there for it.
  - Metadata snapshot: sha256 `faee5ce229c9923914b0ea5ffb7c069eae3d2e19730849f42abd1a2a68d99134` (the same file as in `mskcc_diagnosis_20261223`); all 12,687 images of the main design are in it.
  - Spend: US$6.23 for the machine when A82 and A83 started. Forecast for both: about US$0.50 to 0.80, limit US$2.

## How open points of the protocol were read (written before any weight, fit or score)
1. **Weights and standardisation.** Weights enter the loss only. The feature standardisation stays N0's (unweighted, on the training images used).
2. **Part 2, links.** Each image keeps the random number that A74 used for training and validation; only the threshold changes with the link. The 50/50 to 90/10 sets are therefore nested. The test set uses A74's reversed rule with the seed of the assignment.
3. **Raking.** One round is one pass over all margins, then the cut. It ends when every share is within 1e-6 of its target or after 200 rounds. What remains is reported, not repaired. A category that no image of a group has is left out of that group's target; the balance rule then sees the difference.
4. **RW-all** uses the artifact labels of each benchmark's own files (seven in ISIC 2018, eight in ISIC 2019) and the existing eligibility function (at least 3 images with and 3 without the artifact in each label).
5. **DRO-hair.** Groups start with equal weight. Fifty times: fit to the optimum from the last solution, then multiply each group's weight by exp(0.01 x its mean loss). One last fit with the final weights.
6. **LLR-hair.** The saved N0 classifier is the head fitted on the training set. Its standardised features are kept and a new linear layer is fitted on validation images. It uses the hair labels of the validation images; no other method does.
7. **Balance rule.** One standardised difference per category of each of the five variables, inside each label, hair against no hair; the denominator uses the unweighted shares. A fold fails if any limit is missed in the training or reversed test set of either position. The estimate still uses all five folds.
8. **Body site** is the first level of ISIC's site field. Anogenital region, and no entry, count as other or unknown.
9. **Correlated test sets** of A79 get weights by the same rule (descriptive only). The clean set has no hair and is not weighted or scored.
10. **Visible discs** (Part 1): A74's list. It is committed as extra rows of the new predictions, so that the table can be rebuilt.
