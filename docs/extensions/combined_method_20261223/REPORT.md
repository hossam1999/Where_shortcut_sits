# A84 — One combined method (COMBO-20261223-v1)

**T4 stays the proposed method. T5 passed all four primary tests, but both no-loss tests on PAD-UFES-20 failed, so it does not replace T4 (section 5, row 3).**

T5 is version V3: T4's balanced copies and consistency term, reweighting for all natural artifacts instead of erasure, and two lesion-crop blocks. It was designed after A83's results were known, chosen on validation data, and scored once. All images had been used before in this project. Every row is "*". Protocol: `PROTOCOL.md`; reporting rule: `ADDENDUM_1_REPORTING.md`; log: `STATUS.md`; all numbers: `TABLES.md`. The choices were pushed and verified on the remote (`cb74043`) before the first test score (05:57 UTC, 2026-12-24).

## 1. Registered tests
Primary intervals are 98.75 % (four tests); no-loss intervals are 95 %. A no-loss test holds if the lower limit is above −0.01.

| Test | T5 | Comparator | Difference [interval] | Result |
|---|---|---|---|---|
| P1. ISIC 2018 traps, T5 − T4 | 0.837 | 0.689 | **+0.148** [0.106, 0.190] | pass |
| P2. ISIC 2019 traps, bias 1, T5 − T4 | 0.800 | 0.724 | **+0.075** [0.064, 0.088] | pass |
| P3. ISIC 2018 traps, T5 − reweighting | 0.837 | 0.815 | **+0.022** [0.001, 0.043] | pass |
| P4. ISIC 2019 traps, bias 1, T5 − reweighting | 0.800 | 0.746 | **+0.053** [0.044, 0.063] | pass |

| No-loss test, T5 − T4 | T5 | T4 | Difference [95 %] | Result |
|---|---|---|---|---|
| BCN20000, unmodified | 0.881 | 0.880 | +0.001 [−0.005, 0.007] | pass |
| BCN20000, worse disc position | 0.881 | 0.880 | +0.001 [−0.005, 0.007] | pass |
| **PAD-UFES-20, unmodified** | 0.907 | 0.915 | −0.008 [−0.020, 0.004] | **fail** |
| **PAD-UFES-20, worse disc position** | 0.907 | 0.914 | −0.007 [−0.019, 0.004] | **fail** |
| HAM10000, unmodified | 0.961 | 0.962 | −0.001 [−0.004, 0.002] | pass |
| HAM10000, worse disc position | 0.960 | 0.961 | −0.002 [−0.005, 0.002] | pass |
| HIBA, unmodified | 0.901 | 0.900 | +0.001 [−0.007, 0.009] | pass |
| HIBA, worse disc position | 0.901 | 0.901 | +0.001 [−0.007, 0.009] | pass |
| Nine diagnoses, lesion-disjoint, accuracy (T5-9 − T4-9-Z) | 0.693 | 0.691 | +0.002 [−0.005, 0.009] | pass |

**The PAD-UFES-20 failure means that a loss could not be ruled out, not that a loss was shown.** Both intervals include 0. The test set has 330 images and the intervals are about ±0.012 wide, so T5 would have needed an estimate slightly above T4's to pass. The limit was registered and is not changed for this. The point estimates are below T4 on every PAD-UFES-20 test, and accuracy is lower too (0.836 against 0.858 at threshold 0.5).

## 2. How the version was chosen
Balanced validation AUROC; validation data only. V1 and V2 were not scored on any test set.

| Set | V1 copies + weights | V2 = V1 + erasure | V3 = V1 + lesion crop |
|---|---|---|---|
| ISIC 2018 traps | 0.892 | 0.787 | **0.914** |
| ISIC 2019 traps, bias 1 | 0.925 | 0.918 | **0.932** |
| BCN20000 | 0.8784 | 0.8786 | **0.8787** |
| PAD-UFES-20 | 0.901 | 0.900 | **0.902** |
| HAM10000 | 0.948 | 0.948 | **0.956** |
| HIBA | 0.912 | 0.913 | **0.914** |
| **Mean** | 0.9094 | 0.8908 | **0.9162** |

Validation did not foresee PAD-UFES-20: V3 was marginally the best version there too. The ISIC 2018 column has a limit, see section 5.

## 3. T5, T4, reweighting and the best other method
AUROC, except nine diagnoses. The highest estimate wins the row; many differences are far smaller than their intervals. "Worse" is the lower of the two disc positions. The disc-inside and disc-outside rows, and the other nine-class measures, are in `TABLES.md`.

| Set and test | T5 | T4 | Reweighting | Best other | Winner | T5 − best comparator [95 %] |
|---|---|---|---|---|---|---|
| ISIC 2018 traps | 0.837 | 0.689 | 0.815 | 0.686 (N1) | **T5** | +0.022 [0.006, 0.038] |
| ISIC 2019 traps, bias 1 | 0.800 | 0.724 | 0.746 | 0.726 (N1) | **T5** | +0.053 [0.046, 0.061] |
| ISIC 2019 traps, bias 0.9 | 0.844 | 0.802 | 0.813 | – | **T5** | +0.031 [0.025, 0.038] |
| BCN20000, unmodified | 0.881 | 0.880 | – | 0.882 (T3) | T3 | −0.001 [−0.006, 0.004] |
| BCN20000, worse | 0.881 | 0.880 | – | 0.882 (T3) | T3 | −0.001 [−0.005, 0.004] |
| PAD-UFES-20, unmodified | 0.907 | 0.915 | – | 0.917 (T3) | T3 | −0.010 [−0.021, 0.003] |
| PAD-UFES-20, worse | 0.907 | 0.914 | – | 0.915 (T3) | T3 | −0.008 [−0.020, 0.004] |
| HAM10000, unmodified | 0.961 | 0.962 | – | 0.962 (T3) | T3 | −0.001 [−0.004, 0.002] |
| HAM10000, worse | 0.960 | 0.961 | – | 0.961 (T3) | T3 | −0.002 [−0.005, 0.002] |
| HIBA, unmodified | 0.901 | 0.900 | – | 0.904 (A1-out) | A1-out | −0.003 [−0.024, 0.019] |
| HIBA, worse | 0.901 | 0.901 | – | 0.904 (A1-out) | A1-out | −0.002 [−0.023, 0.020] |
| Hair, trained inside; reversed, inside | 0.633 | 0.644 | – | 0.497 (N0) | T4 | −0.011 [−0.031, 0.008] |
| Hair, trained inside; reversed, outside | 0.780 | 0.770 | – | 0.799 (M0) | M0 | −0.019 [−0.046, 0.008] |
| Hair, trained inside; no hair | 0.750 | 0.760 | – | 0.736 (M0) | T4 | −0.009 [−0.022, 0.004] |
| Hair, trained inside; correlated, inside | 0.926 | 0.940 | – | 0.954 (N0) | N0 | −0.028 [−0.035, −0.021] |
| Hair, trained inside; correlated, outside | 0.693 | 0.736 | – | 0.811 (N0) | N0 | −0.117 [−0.142, −0.093] |
| Hair, trained outside; reversed, inside | 0.739 | 0.753 | – | 0.746 (M0) | T4 | −0.014 [−0.037, 0.009] |
| Hair, trained outside; reversed, outside | 0.501 | 0.486 | – | 0.549 (M0) | M0 | −0.048 [−0.081, −0.017] |
| Hair, trained outside; no hair | 0.638 | 0.647 | – | 0.631 (N0) | T4 | −0.009 [−0.028, 0.010] |
| Hair, trained outside; correlated, inside | 0.746 | 0.781 | – | 0.865 (N0) | N0 | −0.119 [−0.136, −0.103] |
| Hair, trained outside; correlated, outside | 0.904 | 0.918 | – | 0.933 (N0) | N0 | −0.030 [−0.044, −0.016] |
| Nine diagnoses, released split, accuracy | 0.857 | 0.857 | – | 0.850 (WZ) | T5 (tie with T4) | +0.000 [−0.006, 0.006] |
| Nine diagnoses, lesion-disjoint, accuracy | 0.693 | 0.691 | – | 0.693 (WZ) | WZ | −0.000 [−0.006, 0.006] |
| Nine diagnoses, lesion-disjoint, balanced accuracy | 0.417 | 0.433 | – | **0.530** (v7L) | v7L | −0.113 [−0.192, −0.037] |
| Nine diagnoses, lesion-disjoint, macro F1 | 0.441 | 0.461 | – | 0.495 (v7L) | v7L | −0.053 [−0.118, 0.014] |

- N1 = erasure without copies; N0 = plain classifier; T3 = copies without erasure; M0 = masked classifier; A1-out = masked classifier trained with the disc outside; WZ = nine-class classifier without copies or erasure.
- On split 1 of ISIC 2019, bias 1, v7L's saved value is 0.779; T5 is 0.032 higher (no paired interval).
- CPT has 0.623 and CBDebug 0.498 on ISIC 2018. They use other encoders, so this does not compare training methods alone.

## 4. What the result means
- **Against natural artifact links with all artifact labels, T5 was the best classifier tested.** It beat T4 and reweighting in all 14 splits of the three trap-set benchmarks.
- **"Best on all test sets" may not be written.** T5 has the highest estimate in 10 of the 45 rows of `winners.csv`. T3, T4, the masked classifiers, N0, WZ and v7L are higher in the others, and most of these differences are within noise.
- **Natural hair gives no support for T5 over T4.** T5 is below T4 in 8 of the 10 tests. Three of these intervals exclude 0, all with the training link (−0.014, −0.043, −0.035). With the reversed link no difference excludes 0. Its location loss is larger than T4's in both training conditions (+0.021 [0.002, 0.041] and +0.029 [0.005, 0.053]).
- **Nine diagnoses: the weights did not help.** Accuracy is unchanged, and v7L is clearly better in balanced accuracy on the lesion-disjoint splits.
- **At a fixed threshold the gain is smaller.** On ISIC 2018 at 0.5, T5 finds 22 % of the melanomas and its balanced accuracy equals that of reweighting (0.600 and 0.601). With the validation threshold it is 0.739 against 0.719.

## 5. What this study cannot separate
- **The lesion crop.** T4 and reweighting have no crop on the binary sets. On validation the crop alone added 0.022 on ISIC 2018 (V3 − V1), as much as T5's whole lead over reweighting in the test. P3 and P4 therefore do not show that joining copies and weights beats weights alone. V1 was not scored, and may not be.
- **The new selection rule is not the reason for the gain over T4.** T4 with its settings chosen by that rule (T4-bal) has 0.626 on ISIC 2018 and 0.727 on ISIC 2019, against 0.689 and 0.724 with its own.
- **The ISIC 2018 validation sets carry the reversed links of the test sets** (A83), and the registered balancing removed them only in part. They hold 26 to 30 melanomas. In four of five splits the raking stopped after 200 rounds with a remaining difference of 0.19 to 0.52 in the melanoma images, because artifact combinations are missing. The settings of T5 on ISIC 2018, and that set's column in the choice of the version, may therefore profit from the test's own link. Two facts limit this: V3 is also chosen when ISIC 2018 is left out (mean of the other five sets: V1 0.9130, V3 0.9167), and T4 did worse, not better, with settings chosen by this score (T4-bal). In ISIC 2019 and in the natural hair set the balancing reached every target.
- **Training weights in ISIC 2018** also stop after 200 rounds in the melanoma images (remaining difference 0.09), as in A83. They use training images only. The melanoma weights are uneven in all trap sets: the effective share of melanomas is 0.17 to 0.28.
- **T5 needs the labels of all artifacts in training.** On PAD-UFES-20, HAM10000 and HIBA no artifact label is eligible: all weights are 1, and T5 differs from T3 only by the crop and the choice of settings. The PAD-UFES-20 result is therefore about these two, not about reweighting. On BCN20000 the weights are mild (effective share 0.93 or more).

## 6. What the paper may say (section 5, row 3, and addendum 1)
- T4 stays. T5 gets no row, table or text in the paper or its supplement.
- **The paper may make no statement that this result contradicts.** In particular it may not say or imply that no better combination was tried or found, that T4 is the best method against natural artifacts, or that nothing beat reweighting on the two benchmarks.
- The location findings do not depend on this study.

## 7. Checks and deviations
- Before any fit: 41 reused files equal their hashes, and 51 committed numbers were reproduced. 17 tests on made-up data pass.
- **Refits of T3 and T4** (Part 3): all 18 are within 0.01 of the recorded AUROC (largest gap 0.003), so the refits are the comparators, as registered. Against T4's recorded value on PAD-UFES-20 (0.917), T5's gap would be slightly larger (−0.010).
- All seven parts were scored once. Every validation score computed after the freeze equals the frozen one.
- **Order:** the V3 fits of HIBA and ISIC 2018 ran before their crop hashes were pushed. The files have not changed since.
- **PAD-UFES-20 images** come from a Kaggle mirror approved by the author. Count (2,298), total bytes and the metadata hash equal the record. The recorded listing hash could not be reproduced (it depends on the file order of the earlier machine). The training set has 1,515 originals (recorded: 1,513), probably because of the retrained U-Net; T3, T4 and T5 use the same images.
- **Hair crops:** the first run stopped at the first disc image, because the code looked for its hash in the wrong table. Fixed before the freeze; every input equals its audited hash.
- **After scoring:** publishing stopped on a missing import path. It was run with `PYTHONPATH=scripts/replication/v7l_p1`; the frozen code was not edited. `cm_tables.py` was written after scoring; it only arranges committed aggregates.
- PAD-UFES-20 image names hold patient numbers, so its committed predictions carry neutral image numbers.

## 8. Files
`results/extensions/combined_method_20261223/`: `choices.json`, `features.json`, `inventory.json`, `results.csv`, `per_split.csv`, `winners.csv`, `measures.csv`, `measures_winners.csv`, `verdict.json`, `scored/`. Predictions: `results/predictions/A84_combined_method/`. Code: `scripts/replication/extensions/combined_method/`.
