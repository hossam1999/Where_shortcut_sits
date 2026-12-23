# A84 — One combined method: balanced copies and reweighting (COMBO-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any feature, fit or score of this study exists. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. **One attempt:** three versions fixed below, one chosen on training and validation data, scored once. Whatever comes out is reported.

## 0. What is known, and what this study cannot show
- **The idea came after test results.** A83 showed that reweighting by artifact labels (RW-all) beats erasure and T4 on both trap benchmarks: 0.815 against 0.686 and 0.689 (ISIC 2018), 0.746 against 0.726 and 0.724 (ISIC 2019). T4 is robust to the disc. Nobody has fitted the two together. The paper must say that this method was designed with knowledge of these results.
- Every test image was used before, so every row is "*".
- Known, and not expected to change: on BCN20000, PAD-UFES-20 and HAM10000 with the disc, T3 and T4 are within 0.002 of each other (not measured on HIBA). Where the disc is the only artifact label (PAD, HIBA) the new weights are all 1, so a version without erasure equals T3 there. **A gain on the disc sets is not expected; the question there is whether anything is lost.**
- Known higher scores of others that this method may not reach: v7L on ISIC 2019 (0.779, split 1) and in nine-class balanced accuracy (0.530), and results published under other protocols (0.740 and 0.750 on ISIC 2018).
- Not known: any score of a classifier with copies and weights together, on any set.

## 1. The three versions
All use frozen PanDerm-L features, the existing head (`core.PairHead`) and three views of every eligible training image (unmarked, disc inside, disc outside). New: a weight per original image.

| Version | Copies | Weights | Consistency | Erasure | Lesion crop |
|---|---|---|---|---|---|
| **V1** | yes | yes | yes | no | no |
| **V2** | yes | yes | yes | yes, as in T4 | no |
| **V3** | yes | yes | yes | no | yes, the two crop blocks of T4-9-Z; needs a mask at test |

- **Weights:** the raking rule of A83 (`fc.rw_all`, unchanged: inside each diagnosis every eligible artifact label gets the share it has in the whole training set, diagnosis totals unchanged, cut at 20 times the mean, at most 200 rounds). Labels: the natural artifact labels that T4 used on that set. The disc needs no weight, because the copies balance it. No eligible natural label means weights of 1.
- **Objective:** `sum_i w_i (mean_v CE_i + lambda D_i) / N + ||W||^2 / (2CN)`. The weight of an original applies to all its views and to its consistency term. Standardisation and the erasure map are fitted without weights, as in T4.
- **Grid:** C in {0.3, 1, 3, 10, 30}, lambda in {0.01, 0.1, 1}; ties go to the smaller lambda, then the smaller C; the existing grid-failure rule applies.

## 2. Choosing settings and the one version, without test data
- **Balanced validation AUROC:** the validation set of each split, with weights from the same raking rule applied to the validation images and their artifact labels, averaged over unmarked, inside and outside. Reason: plain validation carries the training link (ISIC 2019) or the test link (ISIC 2018), so it would reward shortcuts or leak the test link. On sets without natural labels it equals the plain mean.
- C and lambda: highest balanced validation AUROC, per split.
- **The version:** for each version, the mean over the six binary sets (ISIC 2018 traps, ISIC 2019 traps at bias 1, BCN20000, PAD-UFES-20, HAM10000, HIBA) of its mean balanced validation AUROC over splits. The highest wins. If V1 is within 0.002 of the highest, V1 is taken; otherwise, if V2 is within 0.002 of the highest, V2.
- The chosen version is called **T5** on every set. It is not chosen again per set. The other two versions are **not scored on any test set**.
- `choices.json` (settings, all validation scores, the choice) is pushed and verified on the remote before the first test score.

## 3. Sets and comparators
| Part | Set | Test | Comparators |
|---|---|---|---|
| 1 | ISIC 2018 traps, 5 splits | reversed natural artifacts | T4, RW-all, N1, N0, CPT, CBDebug (saved predictions) |
| 2 | ISIC 2019 traps, bias 1, splits 1 to 5 | the same | T4, RW-all, N1, N0 (saved predictions); v7L on split 1 (saved value) |
| 3 | BCN20000, PAD-UFES-20, HAM10000 | reversed disc, inside and outside; unmarked | T4, T3 |
| 4 | HIBA, 5 folds | the same | T4, both masked classifiers, PanDerm (saved predictions) |
| 5 | ISIC 2019 natural hair, main design of A79 | trained with hair inside and outside, all tests; artifact label: hair | T4, M0, N0 (saved predictions) |
| 6 | Nine diagnoses, BCN20000, released split and five lesion-disjoint splits | unmarked; disc on 10 % of melanomas and 90 % of others | T4-9-Z, PanDerm, v7L |
| 7 | ISIC 2019 traps, bias 0.9, splits 2 to 5 (never scored in this project; the images are not new) | reversed natural artifacts | T4 and RW-all, fitted here by their recorded rules |

- Part 6 uses **T5-9**: T4-9-Z (which already has the crop) plus weights; erasure only if V2 was chosen. Selection by clean validation weighted F1, grid of T4-9-Z.
- Where per-image T4 predictions are not saved (Part 3), T4 and T3 are refitted at their recorded settings on the same features as T5. Each refit must be within 0.01 AUROC of the recorded value; the comparison uses the refit, and a larger gap is reported beside it.
- **T4-bal** (descriptive, Parts 1 and 2): T4 with its settings chosen by the balanced validation AUROC, to separate the effect of the weights from that of the new selection rule.
- MSKCC is not used. Nothing of A74 to A83 is changed.

## 4. Tests
**Primary, family of four, 98.75 % intervals:** ISIC 2018 and ISIC 2019 (bias 1), mean of five splits: **T5 − T4 > 0** (P1, P2) and **T5 − RW-all > 0** (P3, P4).

**No loss (non-inferiority to T4), one-sided through 95 % two-sided intervals; all must hold:** lower limit of T5 − T4 above **−0.01**
- in AUROC at the worse disc position (the same position rule as in the paper) on BCN20000, PAD-UFES-20, HAM10000 and HIBA;
- in AUROC on unmarked images of the same four sets;
- in nine-class accuracy on the lesion-disjoint splits against T4-9-Z (one percentage point).

**Descriptive, 95 %:** every other comparison of section 3; accuracy, balanced accuracy, sensitivity and specificity at 0.5 and at the validation threshold on every set; location loss; per split values; Part 7.

Intervals: 10,000 paired draws (at least 9,900 valid), resampling units and seeds of the study that each comparator comes from. The fitted models are fixed.

## 5. What may be written
| Result | Consequence |
|---|---|
| P1 and P2 pass and every no-loss test holds | T5 replaces T4 as the proposed method; T4 stays in the supplement. Wording: "better than erasure-based T4 against natural artifacts, without a measurable loss elsewhere" |
| P3 and P4 also pass | additionally: "better than reweighting alone in both benchmarks" |
| Only one of P1, P2, or a no-loss test fails | T4 stays. T5 is one row in the supplement with its result, and the failed test is named |
| P1 and P2 fail | the same, with "the combination did not improve on T4" |
- "Best on all test sets" may be written only if no comparator of section 3, on any set and any reported measure, scores higher. Otherwise the text names where others are higher. **It is not a goal that may change the method.**
- In every case the paper says: designed after A83's results were known; chosen on validation data; scored once; all images used before.
- The location findings of the paper do not depend on this study and are not touched.

## 6. Order and rules
1. Inventory of images, masks, features and saved predictions by hash; reproduce the committed numbers of T4 and RW-all from `results/predictions/` before anything else. What is missing is rebuilt with the committed code from the official sources; no substitute data.
2. Tests on made-up data: weights of 1 give T3 and T4 back (tolerance 1e-8); an original with weight 2 equals the same original twice; raking reaches its targets; shuffled test labels change no setting; no test label is read before the freeze.
3. Features. The GPU is needed for missing disc renders and for the crops of V3. CPU fits of V1 and V2 can start meanwhile. Hashes pushed.
4. Selection for all versions and sets, then the choice of the one version, `choices.json` pushed and verified.
5. Each part scored once behind a start marker. All seven parts are scored and reported whatever the first shows.
6. **After the first test score:** no new version, weight rule, grid, label, encoder, set or split. No second attempt under another name.
7. A failure or a part that cannot be run is reported as such and does not stop the others.
- Committed: code, tests, aggregates, hashes, `choices.json`, and per-image predictions with the column whitelist of A80 in `results/predictions/A84_combined_method/`. No images, masks, features, weights per image, age, sex or site.
- Outputs: `results/extensions/combined_method_20261223/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/combined_method/`.
