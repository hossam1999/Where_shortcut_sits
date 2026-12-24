# A87 report — settings chosen on training images only (2026-12-24)

**Reweighting did better than erasure in both benchmarks, also when settings were chosen on training images only. The lead of T5 over reweighting alone in ISIC 2018 is kept, but it is small (+0.013). No lead of T4 over CPT was shown with these settings.**

All rows are "*": every image was used in earlier studies. Reversed test, mean of five splits, PanDerm-L features. T5 is A84's version V3.

## 1. Old and new values

| Benchmark | Classifier | Old settings | New settings | New − old |
|---|---|---|---|---|
| ISIC 2018 | Plain (N0) | 0.455 | 0.446 | −0.009 |
| ISIC 2018 | Erasure alone (N1) | 0.686 | 0.662 | −0.024 |
| ISIC 2018 | Reweighting alone (RW-all) | 0.815 | 0.811 | −0.004 |
| ISIC 2018 | T4 | 0.689 | 0.652 | −0.037 |
| ISIC 2018 | T5 | 0.837 | 0.824 | −0.013 |
| ISIC 2019 | Plain (N0) | 0.570 | 0.575 | +0.004 |
| ISIC 2019 | Erasure alone (N1) | 0.726 | 0.756 | +0.030 |
| ISIC 2019 | Reweighting alone (RW-all) | 0.746 | 0.805 | +0.058 |

- **ISIC 2018:** all five values fall, T4 the most. The old settings were chosen on validation images that carry the test link.
- **ISIC 2019:** all three values rise. There the old settings were chosen on validation images that carry the training link.

As registered, the main text and the abstract take the new ISIC 2018 values for erasure (0.662), reweighting (0.811) and T5 (0.824). The first values stay in the supplementary table. The results of A75, A83 and A84 are not changed.

## 2. Registered tests (family of three, 98.33 % intervals)

| Test | Difference | 98.33 % interval | Result | With the old settings |
|---|---|---|---|---|
| P1: RW-all − N1, ISIC 2018 | +0.149 | [0.113, 0.184] | above 0 | +0.129 |
| P2: RW-all − N1, ISIC 2019 | +0.049 | [0.039, 0.059] | above 0 | +0.021 |
| P3: T5 − RW-all, ISIC 2018 | +0.013 | [0.003, 0.024] | above 0 | +0.022 |

**Registered wording (section 4)**
- "Reweighting did better than erasure in both benchmarks, also when settings were chosen on training images only."
- The lead of T5 over reweighting alone is kept.
- **T4 minus CPT includes 0, so the paper says that no lead over CPT was shown with these settings.**

## 3. T4 and T5 against our CPT run, ISIC 2018 (95 %, descriptive)

| Difference | New settings | Old settings |
|---|---|---|
| T4 − CPT | +0.029 [−0.005, 0.063] | +0.066 |
| T5 − CPT | +0.201 [0.171, 0.230] | +0.214 |

CPT's settings were also chosen on images with the test link, and CPT was not tuned again. The comparison with the new settings therefore favours CPT, if anything.

## 4. Test AUROC at every C (descriptive)

| Benchmark | Classifier | C = 0.3 | C = 1 | C = 3 | C = 10 | C = 30 |
|---|---|---|---|---|---|---|
| ISIC 2018 | Erasure alone (N1) | 0.686 | 0.662 | 0.638 | 0.615 | 0.602 |
| ISIC 2018 | Reweighting alone (RW-all) | 0.824 | 0.814 | 0.805 | 0.796 | 0.789 |
| ISIC 2019 | Erasure alone (N1) | 0.770 | 0.756 | 0.741 | 0.729 | 0.721 |
| ISIC 2019 | Reweighting alone (RW-all) | 0.813 | 0.807 | 0.793 | 0.771 | 0.746 |

- **At the same C, reweighting is above erasure at all five values in both benchmarks** (+0.138 to +0.187 in ISIC 2018, +0.025 to +0.052 in ISIC 2019).
- In ISIC 2018 even the lowest value of reweighting (0.789) is above the highest value of erasure (0.686). In ISIC 2019 it is not (0.746 against 0.770), so there the choice of C matters for the comparison.
- All four rows are highest at C = 0.3, the smallest value of the grid. Smaller values were not tried, and none may be added now.

## 5. Limits
- **The lead of T5 over reweighting is about the size of the effect of C.** Reweighting at C = 0.3 reaches 0.824 on the test images, the same as T5 with its chosen settings. P3 is passed as registered, but the lead is not large.
- **A84's lead of T5 over reweighting in ISIC 2019 is now in doubt.** A84 reported 0.800 against 0.746 as a passed test (+0.053). There T5's settings were chosen with the balanced validation score and those of reweighting without it. Under the new rule reweighting alone reaches 0.805. T5 was not tuned again on ISIC 2019 (section 2 of the protocol), so there is no fair comparison under one rule. The registered result of A84 stays as it is, but the text should not use it without this remark.
- **The link could not be fully removed from the held-out folds of ISIC 2018.** The folds are small (about 354 images), and in 23 of 25 the weights left a difference of more than 0.05 in the share of some artifact (largest 0.25). The remaining link is the training link, not the test link. In ISIC 2019 nothing above 0.05 was left in any fold.
- All images were used before, and the grids are those of the earlier studies.

## 6. Checks and differences from the protocol
- **Inventory:** nothing was missing. The 18 reused files equal the hashes frozen by A83 or A84. The ISIC 2019 lesion table had no earlier hash there; it was recorded now.
- **Reproduction of split 1:** difference 0 for all classifiers at the recorded settings (Table 8). N0 was added to this check.
- **Failed settings:** none, in 40 selections.
- **Tests on made-up data:** all 20 pass.
- **Order:** selection finished 16:54 UTC; `choices.json` was pushed in `74c1099` and compared with the copy on GitHub at 16:55; scored once after that, behind `scored/all.started`. All bootstrap draws were valid.
- **Readings of the protocol, fixed before the first selection fit** (STATUS, 15:28):
  1. For T4 and T5 every held-out image is scored in all three versions. A84 put the disc only on images that carry it in the training environment, which would bring a link back into the score.
  2. A setting that fails in a fold or in the refit is excluded. The older rule that stops a classifier after many failures is not used. No setting failed, so this changed nothing.
  3. An artifact label with fewer than 3 images with or without it in a class of a held-out fold gets weight 1, as in A83 and A84.
- **Difference from the protocol:** none known.
- Tables 1 to 8 below are written by `rt_report.py`. `rt_run.py verify` rebuilds all statistics from the committed predictions, with identical files.

## 7. Tables
<!-- TABLES -->

### Table 1. Old and new values, reversed test, mean of five splits (AUROC, 95 % interval) *

| Benchmark | Classifier | Old settings | New settings | New − old |
|---|---|---|---|---|
| ISIC 2018 | Plain (N0) | 0.455 [0.405, 0.505] | 0.446 [0.395, 0.497] | −0.009 |
| ISIC 2018 | Erasure alone (N1) | 0.686 [0.640, 0.728] | 0.662 [0.617, 0.706] | −0.024 |
| ISIC 2018 | Reweighting alone (RW-all) | 0.815 [0.777, 0.848] | 0.811 [0.774, 0.845] | −0.004 |
| ISIC 2018 | T4 | 0.689 [0.642, 0.732] | 0.652 [0.607, 0.695] | −0.037 |
| ISIC 2018 | T5 | 0.837 [0.803, 0.869] | 0.824 [0.788, 0.858] | −0.013 |
| ISIC 2019 | Plain (N0) | 0.570 [0.546, 0.594] | 0.575 [0.551, 0.599] | +0.004 |
| ISIC 2019 | Erasure alone (N1) | 0.726 [0.705, 0.745] | 0.756 [0.735, 0.776] | +0.030 |
| ISIC 2019 | Reweighting alone (RW-all) | 0.746 [0.725, 0.766] | 0.805 [0.784, 0.824] | +0.058 |

For comparison, ISIC 2018, old values: T4 with A84's balanced validation score 0.626 [0.582, 0.669]; our CPT run 0.623 [0.592, 0.654].

### Table 2. Registered tests *

| Test | Benchmark | Difference | 98.33 % interval | Interval | Difference with the old settings |
|---|---|---|---|---|---|
| P1: RW-all − N1 | ISIC 2018 | +0.149 | [0.113, 0.184] | above 0 | +0.129 |
| P2: RW-all − N1 | ISIC 2019 | +0.049 | [0.039, 0.059] | above 0 | +0.021 |
| P3: T5 − RW-all | ISIC 2018 | +0.013 | [0.003, 0.024] | above 0 | +0.022 |

### Table 3. T4 and T5 against our CPT run, ISIC 2018 (95 % interval) *

| Difference | New settings | Old settings |
|---|---|---|
| T4 − CPT | +0.029 [−0.005, 0.063] | +0.066 |
| T5 − CPT | +0.201 [0.171, 0.230] | +0.214 |

### Table 4. Test AUROC at every C, mean of five splits (95 % interval) *

| Benchmark | Classifier | C = 0.3 | C = 1 | C = 3 | C = 10 | C = 30 | Highest − lowest |
|---|---|---|---|---|---|---|---|
| ISIC 2018 | Erasure alone (N1) | 0.686 [0.640, 0.728] | 0.662 [0.617, 0.706] | 0.638 [0.592, 0.682] | 0.615 [0.570, 0.659] | 0.602 [0.557, 0.646] | 0.084 |
| ISIC 2018 | Reweighting alone (RW-all) | 0.824 [0.787, 0.857] | 0.814 [0.777, 0.848] | 0.805 [0.767, 0.840] | 0.796 [0.758, 0.832] | 0.789 [0.750, 0.826] | 0.034 |
| ISIC 2019 | Erasure alone (N1) | 0.770 [0.749, 0.789] | 0.756 [0.735, 0.776] | 0.741 [0.720, 0.762] | 0.729 [0.708, 0.749] | 0.721 [0.701, 0.741] | 0.048 |
| ISIC 2019 | Reweighting alone (RW-all) | 0.813 [0.792, 0.832] | 0.807 [0.786, 0.826] | 0.793 [0.773, 0.812] | 0.771 [0.750, 0.790] | 0.746 [0.725, 0.766] | 0.066 |

| Benchmark | RW-all − N1 at the same C | C = 0.3 | C = 1 | C = 3 | C = 10 | C = 30 |
|---|---|---|---|---|---|---|
| ISIC 2018 | difference | +0.138 | +0.152 | +0.167 | +0.181 | +0.187 |
| ISIC 2019 | difference | +0.043 | +0.051 | +0.052 | +0.042 | +0.025 |

### Table 5. Per split (AUROC) *

| Benchmark | Classifier | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 |
|---|---|---|---|---|---|---|
| ISIC 2018 | N0, old | 0.442 | 0.470 | 0.437 | 0.479 | 0.450 |
| ISIC 2018 | N0, new | 0.432 | 0.453 | 0.427 | 0.479 | 0.440 |
| ISIC 2018 | N1, old | 0.682 | 0.692 | 0.672 | 0.702 | 0.681 |
| ISIC 2018 | N1, new | 0.655 | 0.669 | 0.650 | 0.680 | 0.656 |
| ISIC 2018 | RW-all, old | 0.817 | 0.824 | 0.819 | 0.785 | 0.830 |
| ISIC 2018 | RW-all, new | 0.799 | 0.808 | 0.811 | 0.815 | 0.822 |
| ISIC 2018 | T4, old | 0.685 | 0.689 | 0.674 | 0.708 | 0.688 |
| ISIC 2018 | T4, new | 0.611 | 0.668 | 0.651 | 0.686 | 0.641 |
| ISIC 2018 | T5, old | 0.838 | 0.839 | 0.850 | 0.820 | 0.837 |
| ISIC 2018 | T5, new | 0.820 | 0.821 | 0.816 | 0.839 | 0.825 |
| ISIC 2019 | N0, old | 0.570 | 0.594 | 0.542 | 0.577 | 0.568 |
| ISIC 2019 | N0, new | 0.595 | 0.594 | 0.566 | 0.550 | 0.568 |
| ISIC 2019 | N1, old | 0.726 | 0.723 | 0.731 | 0.712 | 0.735 |
| ISIC 2019 | N1, new | 0.762 | 0.759 | 0.757 | 0.738 | 0.762 |
| ISIC 2019 | RW-all, old | 0.754 | 0.745 | 0.749 | 0.727 | 0.756 |
| ISIC 2019 | RW-all, new | 0.817 | 0.789 | 0.810 | 0.792 | 0.815 |
| ISIC 2018 | RW-all − N1, new (95 %) | +0.144 [0.109, 0.180] | +0.138 [0.105, 0.172] | +0.161 [0.129, 0.194] | +0.135 [0.102, 0.167] | +0.166 [0.134, 0.198] |
| ISIC 2019 | RW-all − N1, new (95 %) | +0.055 [0.046, 0.064] | +0.030 [0.021, 0.040] | +0.053 [0.044, 0.063] | +0.054 [0.044, 0.064] | +0.052 [0.043, 0.062] |

### Table 6. Chosen settings (C, for T4 and T5 lambda/C) and cross-validation scores

| Benchmark | Classifier | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | Mean score | Failed settings |
|---|---|---|---|---|---|---|---|---|
| ISIC 2018 | N0 | 3 | 3 | 3 | 3 | 3 | 0.879 | 0 |
| ISIC 2018 | N1 | 1 | 1 | 1 | 1 | 1 | 0.878 | 0 |
| ISIC 2018 | RW-all | 3 | 3 | 1 | 1 | 1 | 0.895 | 0 |
| ISIC 2018 | T4 | 1/10 | 0.01/1 | 0.01/1 | 0.01/1 | 1/3 | 0.871 | 0 |
| ISIC 2018 | T5 | 0.1/1 | 0.01/1 | 0.01/1 | 0.1/0.3 | 0.01/1 | 0.893 | 0 |
| ISIC 2019 | N0 | 10 | 10 | 3 | 3 | 3 | 0.877 | 0 |
| ISIC 2019 | N1 | 1 | 1 | 1 | 1 | 1 | 0.882 | 0 |
| ISIC 2019 | RW-all | 1 | 3 | 1 | 1 | 1 | 0.894 | 0 |

### Table 7. What the held-out weights left over

| Benchmark | Largest remaining difference of an artifact share, worst fold, by split | Folds (of 25) with a difference above 0.05 |
|---|---|---|
| ISIC 2018 | 0.23; 0.15; 0.23; 0.22; 0.25 | 23 |
| ISIC 2019 | 0.00; 0.00; 0.00; 0.00; 0.00 | 0 |

### Table 8. Reproduction of split 1 at the recorded settings

| Benchmark | Classifier | Committed | Fitted again | Difference |
|---|---|---|---|---|
| ISIC 2018 | N0 | 0.441589 | 0.441589 | 0.0e+00 |
| ISIC 2018 | N1 | 0.681862 | 0.681862 | 0.0e+00 |
| ISIC 2018 | RW-all | 0.816686 | 0.816686 | 0.0e+00 |
| ISIC 2018 | T4 | 0.684604 | 0.684604 | 0.0e+00 |
| ISIC 2018 | T4 by stages.fit8 | 0.684604 | 0.684604 | 0.0e+00 |
| ISIC 2018 | T5 | 0.837705 | 0.837705 | 0.0e+00 |
| ISIC 2019 | N0 | 0.570248 | 0.570248 | 0.0e+00 |
| ISIC 2019 | N1 | 0.726026 | 0.726026 | 0.0e+00 |
| ISIC 2019 | RW-all | 0.753922 | 0.753922 | 0.0e+00 |

<!-- END TABLES -->
