# A88 report: weaker links, a disc without a link, stronger regularization (2026-12-24)

**Masking gave no benefit with the disc inside at weaker links either. With the disc outside, no protection was shown at 60/40; masking also protected at weaker links, here at 70/30. Reweighting did better than erasure also on an unbiased test.**

All rows are "\*": every image was used in earlier studies. The encoder is PanDerm-L with fixed weights. Part 2 (pasted hair) was not run, as the protocol says.

## 1. Part 1: mask against whole image at weaker links (HIBA)

The disc is in the same place in training and test. The test link is always reversed (10/90). Each value is the mean of five disc assignments and five folds. Family of four tests, 98.75 % intervals.

| Link in training | Disc | Mask | Whole image | Mask − whole image | 98.75 % interval | Result |
|---|---|---|---|---|---|---|
| 60/40 | inside | 0.872 | 0.870 | +0.001 | [−0.025, 0.027] | includes 0 |
| 70/30 | inside | 0.809 | 0.812 | −0.003 | [−0.034, 0.026] | includes 0 |
| 60/40 | outside | 0.904 | 0.888 | +0.015 | [−0.008, 0.039] | includes 0 |
| 70/30 | outside | 0.904 | 0.873 | +0.030 | [0.006, 0.057] | above 0 |

Registered wording that applies:

- Inside: "Masking gave no benefit with the disc inside at weaker links either".
- Outside, 60/40: "no protection was shown at 60/40".
- Outside, 70/30: "Masking also protected at weaker links". Of the two links tested, this holds for 70/30 only.

An interval that includes 0 does not prove that there is no effect. With the disc inside, the intervals leave room for a difference of about 0.03 in either direction.

The other links are descriptive (95 % intervals, Table 2):

- **Disc outside:** the gain of the mask grows with the link: +0.003 at 50/50, +0.015, +0.030, +0.058, and +0.100 [0.077, 0.130] at 90/10.
- **Disc inside:** the difference is close to 0 up to 70/30, −0.019 [−0.049, 0.009] at 80/20 and −0.046 [−0.078, −0.014] at 90/10. At the strongest link the mask was worse than the whole image.
- **Gain outside minus gain inside:** −0.002 [−0.007, 0.003] at 50/50, then above 0 at every link, from +0.014 [0.007, 0.022] at 60/40 to +0.147 [0.119, 0.179] at 90/10.
- **Spread:** at 60/40 and 70/30 all five assignments give a gain above 0 with the disc outside. With the disc inside the sign changes between assignments at these two links, and all five are below 0 at 80/20 and 90/10 (Table 4).

## 2. Part 3: a disc without a link at test (descriptive)

The saved classifiers were trained with a 90/10 link. At test every photograph carries the disc with probability 50 %, whatever its diagnosis. "Cost" is this AUROC minus the AUROC on unmodified photographs (Table 6).

| Data set | Mask, trained inside: cost of a disc inside | Whole image, trained inside: cost of a disc inside | Mask, trained outside: cost of a disc outside | Whole image, trained outside: cost of a disc outside |
|---|---|---|---|---|
| HIBA | −0.100 [−0.129, −0.070] | −0.089 [−0.116, −0.063] | 0.000 | −0.027 [−0.042, −0.014] |
| BCN20000 | −0.099 [−0.114, −0.085] | −0.099 [−0.115, −0.084] | 0.000 | −0.065 [−0.078, −0.053] |
| PAD-UFES-20 | −0.075 [−0.117, −0.032] | −0.052 [−0.085, −0.018] | 0.000 | −0.037 [−0.067, −0.006] |
| HAM10000 | −0.075 [−0.092, −0.059] | −0.075 [−0.092, −0.059] | 0.000 | −0.040 [−0.050, −0.031] |

- **A disc inside** lowers the AUROC of classifiers trained with the disc inside by 0.05 to 0.10, with the mask and with the whole image, although the disc says nothing about the diagnosis in this test.
- **A disc outside** does not reach the masked classifiers (0.000 to three decimals). It costs the whole-image classifiers trained with it 0.03 to 0.07.
- **Mask minus whole image** (Table 8), disc outside at test: above 0 in HIBA, BCN20000 and HAM10000; the intervals include 0 in PAD-UFES-20. Disc inside at test, trained inside: about 0 in HIBA and HAM10000, slightly below 0 in BCN20000 (−0.009 [−0.018, −0.001]) and below 0 in PAD-UFES-20 (−0.064 [−0.094, −0.035]).

## 3. Part 4: stronger regularization and the unbiased test (descriptive)

| Benchmark, reversed test | Classifier | C = 0.01 | C = 0.03 | C = 0.1 | C = 0.3 (A87) |
|---|---|---|---|---|---|
| ISIC 2018 | Erasure alone (N1) | 0.696 | 0.703 | 0.699 | 0.686 |
| ISIC 2018 | Reweighting alone (RW-all) | 0.851 | 0.842 | 0.833 | 0.824 |
| ISIC 2019 | Erasure alone (N1) | 0.782 | 0.784 | 0.779 | 0.770 |
| ISIC 2019 | Reweighting alone (RW-all) | 0.803 | 0.808 | 0.812 | 0.813 |

- Reweighting is above erasure at every C from 0.01 to 30 in both benchmarks, and every 95 % interval of the difference is above 0 (Table 9).
- The lead depends on C. In ISIC 2019 it is smallest at C = 0.01 (+0.020 [0.012, 0.028]).
- In ISIC 2018 reweighting is still rising at C = 0.01, the smallest value tried, so the grid of A87 did not contain its best test value. **No setting is chosen from this table and no value of A87 changes.** These are test scores.

**Unbiased ISIC 2019 test** (1,831 images, classifiers of A87, bias 1, split 1): plain 0.600 [0.562, 0.636], erasure 0.755 [0.721, 0.786], reweighting 0.810 [0.776, 0.840]. RW-all − N1 = **+0.055 [0.040, 0.070]**: "also on an unbiased test". This is one split.

## 4. Failed settings, missing files, differences from the protocol

- **Failed settings:** none. All 45 tasks finished; all 250 whole-image choices and all 60 fits of Part 4 were usable.
- **Missing files:** disc features of 518 test images that never carried a disc in an earlier study (BCN20000 250, PAD-UFES-20 84, HAM10000 184). They were made with A86's code, images, masks and disc places. 12 images per data set that A86 already had were extracted again: difference exactly 0.
- **Difference from the protocol:** these features were made on the GPU; the protocol says CPU for Part 3.
- **Classifiers of HIBA** were never saved as files. They were fitted again at the recorded settings; the hashes of their weights equal the recorded ones.
- **Check of Part 1:** 90/10 with assignment 0 gives A83's whole-image classifiers back (same settings and same weights).
- **HAM10000:** the earlier values beside Part 3 for the masked classifiers are the saved predictions of the corrected am. 16 rows. The new test uses A86's rebuilt classifiers, whose AUROCs differ from them by at most 0.00001.
- **Reading of the protocol:** the readings fixed before the first fit are in STATUS.md.
- **Numbers that existed already:** none of the requested ones. A87's values at C = 0.3 to 30 were taken from its committed predictions.

## 5. All tables

<!-- TABLES -->

### Table 1. Family W: mask − whole image at weaker links, HIBA, mean of five assignments *

| Link | Disc (training and test) | Mask | Whole image | Difference | 98.75 % interval | Result |
|---|---|---|---|---|---|---|
| 60/40 | inside | 0.872 | 0.870 | +0.001 | [−0.025, 0.027] | includes 0 |
| 70/30 | inside | 0.809 | 0.812 | −0.003 | [−0.034, 0.026] | includes 0 |
| 60/40 | outside | 0.904 | 0.888 | +0.015 | [−0.008, 0.039] | includes 0 |
| 70/30 | outside | 0.904 | 0.873 | +0.030 | [0.006, 0.057] | above 0 |

### Table 2. All links, HIBA, reversed test (AUROC, 95 % interval) *

| Disc | Link | Mask | Whole image | Mask − whole image |
|---|---|---|---|---|
| inside | 50/50 | 0.909 [0.875, 0.933] | 0.904 [0.871, 0.928] | +0.005 [−0.013, 0.022] |
| inside | 60/40 | 0.872 [0.830, 0.901] | 0.870 [0.830, 0.900] | +0.001 [−0.020, 0.021] |
| inside | 70/30 | 0.809 [0.757, 0.846] | 0.812 [0.762, 0.849] | −0.003 [−0.027, 0.019] |
| inside | 80/20 | 0.691 [0.630, 0.737] | 0.710 [0.651, 0.756] | −0.019 [−0.049, 0.009] |
| inside | 90/10 | 0.498 [0.436, 0.548] | 0.544 [0.480, 0.596] | −0.046 [−0.078, −0.014] |
| outside | 50/50 | 0.904 [0.869, 0.929] | 0.901 [0.866, 0.926] | +0.003 [−0.015, 0.020] |
| outside | 60/40 | 0.904 [0.869, 0.929] | 0.888 [0.850, 0.916] | +0.015 [−0.003, 0.034] |
| outside | 70/30 | 0.904 [0.869, 0.929] | 0.873 [0.832, 0.903] | +0.030 [0.012, 0.051] |
| outside | 80/20 | 0.904 [0.869, 0.929] | 0.845 [0.800, 0.879] | +0.058 [0.038, 0.082] |
| outside | 90/10 | 0.904 [0.869, 0.929] | 0.803 [0.753, 0.841] | +0.100 [0.077, 0.130] |

### Table 3. Gain of the mask outside minus inside, and spread over the five assignments *

| Link | Gain outside − gain inside (95 %) | Its range; SD | Gain inside: range; SD | Gain outside: range; SD |
|---|---|---|---|---|
| 50/50 | −0.002 [−0.007, 0.003] | −0.010 to +0.006; 0.008 | −0.005 to +0.009; 0.006 | −0.003 to +0.013; 0.006 |
| 60/40 | +0.014 [0.007, 0.022] | +0.004 to +0.031; 0.011 | −0.006 to +0.008; 0.006 | +0.009 to +0.027; 0.007 |
| 70/30 | +0.034 [0.022, 0.048] | +0.020 to +0.059; 0.016 | −0.019 to +0.008; 0.012 | +0.022 to +0.048; 0.011 |
| 80/20 | +0.077 [0.058, 0.102] | +0.056 to +0.098; 0.018 | −0.047 to −0.005; 0.017 | +0.051 to +0.072; 0.008 |
| 90/10 | +0.147 [0.119, 0.179] | +0.133 to +0.167; 0.014 | −0.064 to −0.037; 0.011 | +0.094 to +0.110; 0.006 |

### Table 4. Mask − whole image for every assignment *

| Disc | Link | Assignment 0 | Assignment 1 | Assignment 2 | Assignment 3 | Assignment 4 |
|---|---|---|---|---|---|---|
| inside | 50/50 | +0.008 | +0.007 | +0.009 | −0.005 | +0.005 |
| inside | 60/40 | −0.005 | +0.006 | +0.008 | −0.006 | +0.004 |
| inside | 70/30 | −0.011 | −0.003 | +0.008 | −0.019 | +0.008 |
| inside | 80/20 | −0.021 | −0.005 | −0.015 | −0.047 | −0.008 |
| inside | 90/10 | −0.046 | −0.037 | −0.047 | −0.064 | −0.038 |
| outside | 50/50 | +0.013 | −0.003 | 0.000 | +0.001 | +0.003 |
| outside | 60/40 | +0.027 | +0.009 | +0.014 | +0.011 | +0.017 |
| outside | 70/30 | +0.048 | +0.022 | +0.028 | +0.022 | +0.031 |
| outside | 80/20 | +0.072 | +0.051 | +0.060 | +0.052 | +0.058 |
| outside | 90/10 | +0.110 | +0.096 | +0.094 | +0.103 | +0.099 |

### Table 5. Settings chosen for the whole-image classifiers (alpha/C: number of the 25 fits)

| Link | Trained with the disc inside | Trained with the disc outside | Failed settings |
|---|---|---|---|
| 50/50 | 0.5/1: 3, 0.5/10: 7, 0.5/3: 2, 0.5/30: 4, 1/0.3: 2, 1/1: 2, 1/10: 2, 1/3: 2, 1/30: 1 | 0.5/1: 4, 0.5/10: 6, 0.5/3: 3, 0.5/30: 1, 1/0.3: 1, 1/1: 2, 1/10: 1, 1/3: 7 | 0 |
| 60/40 | 0.5/1: 5, 0.5/10: 5, 0.5/3: 1, 0.5/30: 3, 1/0.3: 1, 1/1: 1, 1/10: 3, 1/3: 5, 1/30: 1 | 0.5/1: 1, 0.5/10: 7, 0.5/3: 2, 0.5/30: 3, 1/0.3: 6, 1/10: 1, 1/3: 5 | 0 |
| 70/30 | 0.5/1: 4, 0.5/10: 3, 0.5/3: 4, 0.5/30: 3, 1/0.3: 1, 1/1: 2, 1/3: 8 | 0.5/1: 4, 0.5/10: 7, 0.5/3: 4, 0.5/30: 2, 1/1: 1, 1/10: 1, 1/3: 6 | 0 |
| 80/20 | 0.5/10: 3, 0.5/3: 2, 0.5/30: 2, 1/0.3: 5, 1/1: 6, 1/10: 3, 1/3: 3, 1/30: 1 | 0.5/1: 3, 0.5/10: 8, 0.5/3: 2, 1/0.3: 3, 1/1: 2, 1/10: 1, 1/3: 6 | 0 |
| 90/10 | 0.5/0.3: 1, 0.5/10: 4, 0.5/3: 3, 0.5/30: 6, 1/0.3: 1, 1/1: 3, 1/10: 1, 1/3: 5, 1/30: 1 | 0.5/0.3: 1, 0.5/1: 1, 0.5/10: 4, 0.5/3: 2, 0.5/30: 4, 1/0.3: 3, 1/1: 2, 1/10: 1, 1/3: 7 | 0 |

### Table 6. A disc without a link at test: every photograph carries it with probability 50 % (AUROC, 95 % interval) *

| Data set | Classifier | Unmodified | Disc inside, no link | Disc outside, no link | Cost inside | Cost outside |
|---|---|---|---|---|---|---|
| HIBA | Mask, trained with the disc inside | 0.884 [0.844, 0.912] | 0.784 [0.737, 0.820] | 0.884 [0.844, 0.912] | −0.100 [−0.129, −0.070] | 0.000 [0.000, 0.000] |
| HIBA | Mask, trained with the disc outside | 0.904 [0.869, 0.929] | 0.900 [0.864, 0.925] | 0.904 [0.869, 0.929] | −0.004 [−0.009, 0.001] | 0.000 [0.000, 0.000] |
| HIBA | Whole image, trained with the disc inside | 0.874 [0.834, 0.904] | 0.785 [0.738, 0.823] | 0.813 [0.767, 0.849] | −0.089 [−0.116, −0.063] | −0.061 [−0.081, −0.043] |
| HIBA | Whole image, trained with the disc outside | 0.897 [0.861, 0.922] | 0.871 [0.830, 0.899] | 0.869 [0.830, 0.898] | −0.026 [−0.040, −0.014] | −0.027 [−0.042, −0.014] |
| BCN20000 | Mask, trained with the disc inside | 0.852 [0.821, 0.877] | 0.753 [0.722, 0.778] | 0.852 [0.821, 0.877] | −0.099 [−0.114, −0.085] | 0.000 [0.000, 0.000] |
| BCN20000 | Mask, trained with the disc outside | 0.853 [0.821, 0.879] | 0.840 [0.808, 0.866] | 0.853 [0.821, 0.879] | −0.013 [−0.020, −0.007] | 0.000 [0.000, 0.000] |
| BCN20000 | Whole image, trained with the disc inside | 0.862 [0.830, 0.886] | 0.762 [0.731, 0.788] | 0.792 [0.761, 0.817] | −0.099 [−0.115, −0.084] | −0.070 [−0.082, −0.058] |
| BCN20000 | Whole image, trained with the disc outside | 0.857 [0.826, 0.883] | 0.813 [0.780, 0.839] | 0.792 [0.760, 0.818] | −0.045 [−0.055, −0.035] | −0.065 [−0.078, −0.053] |
| PAD-UFES-20 | Mask, trained with the disc inside | 0.842 [0.795, 0.886] | 0.767 [0.713, 0.818] | 0.842 [0.795, 0.886] | −0.075 [−0.117, −0.032] | 0.000 [0.000, 0.000] |
| PAD-UFES-20 | Mask, trained with the disc outside | 0.865 [0.821, 0.905] | 0.864 [0.821, 0.902] | 0.865 [0.821, 0.905] | −0.001 [−0.012, 0.010] | 0.000 [0.000, 0.000] |
| PAD-UFES-20 | Whole image, trained with the disc inside | 0.883 [0.839, 0.921] | 0.831 [0.784, 0.874] | 0.854 [0.810, 0.895] | −0.052 [−0.085, −0.018] | −0.029 [−0.057, 0.001] |
| PAD-UFES-20 | Whole image, trained with the disc outside | 0.889 [0.847, 0.926] | 0.848 [0.803, 0.888] | 0.852 [0.807, 0.891] | −0.041 [−0.070, −0.012] | −0.037 [−0.067, −0.006] |
| HAM10000 | Mask, trained with the disc inside | 0.942 [0.929, 0.955] | 0.867 [0.846, 0.888] | 0.942 [0.929, 0.955] | −0.075 [−0.092, −0.059] | 0.000 [0.000, 0.000] |
| HAM10000 | Mask, trained with the disc outside | 0.951 [0.939, 0.963] | 0.931 [0.916, 0.945] | 0.951 [0.939, 0.963] | −0.021 [−0.031, −0.011] | 0.000 [0.000, 0.000] |
| HAM10000 | Whole image, trained with the disc inside | 0.938 [0.925, 0.951] | 0.863 [0.841, 0.884] | 0.891 [0.872, 0.908] | −0.075 [−0.092, −0.059] | −0.048 [−0.058, −0.037] |
| HAM10000 | Whole image, trained with the disc outside | 0.950 [0.938, 0.961] | 0.932 [0.917, 0.946] | 0.910 [0.892, 0.926] | −0.018 [−0.025, −0.011] | −0.040 [−0.050, −0.031] |

Cost: no link minus unmodified.

### Table 7. The same classifiers with the reversed link at test, for comparison (committed in A74, A83, A86) *

| Data set | Classifier | Disc inside, reversed link | Disc outside, reversed link |
|---|---|---|---|
| HIBA | Mask, trained with the disc inside | 0.467 [0.397, 0.523] | 0.884 [0.844, 0.912] |
| HIBA | Mask, trained with the disc outside | 0.904 [0.869, 0.930] | 0.904 [0.869, 0.929] |
| HIBA | Whole image, trained with the disc inside | 0.512 [0.441, 0.569] | 0.692 [0.630, 0.737] |
| HIBA | Whole image, trained with the disc outside | 0.782 [0.728, 0.821] | 0.794 [0.742, 0.832] |
| BCN20000 | Mask, trained with the disc inside | 0.449 [0.397, 0.493] | 0.852 [0.821, 0.877] |
| BCN20000 | Mask, trained with the disc outside | 0.902 [0.877, 0.922] | 0.853 [0.821, 0.879] |
| BCN20000 | Whole image, trained with the disc inside | 0.460 [0.408, 0.504] | 0.603 [0.555, 0.643] |
| BCN20000 | Whole image, trained with the disc outside | 0.650 [0.600, 0.691] | 0.575 [0.523, 0.618] |
| PAD-UFES-20 | Mask, trained with the disc inside | 0.430 [0.362, 0.497] | 0.842 [0.795, 0.886] |
| PAD-UFES-20 | Mask, trained with the disc outside | 0.884 [0.842, 0.920] | 0.865 [0.821, 0.905] |
| PAD-UFES-20 | Whole image, trained with the disc inside | 0.569 [0.503, 0.635] | 0.636 [0.570, 0.700] |
| PAD-UFES-20 | Whole image, trained with the disc outside | 0.623 [0.557, 0.686] | 0.605 [0.538, 0.671] |
| HAM10000 | Mask, trained with the disc inside | 0.655 [0.624, 0.685] | – |
| HAM10000 | Mask, trained with the disc outside | – | 0.951 [0.939, 0.963] |
| HAM10000 | Whole image, trained with the disc inside | 0.650 [0.618, 0.680] | – |
| HAM10000 | Whole image, trained with the disc outside | – | 0.834 [0.810, 0.856] |

–: not scored in the earlier study.

### Table 8. Mask − whole image when the disc has no link at test (95 % interval) *

| Data set | Trained with the disc | Disc inside at test | Disc outside at test |
|---|---|---|---|
| HIBA | inside | −0.002 [−0.021, 0.019] | +0.070 [0.043, 0.099] |
| HIBA | outside | +0.029 [0.010, 0.050] | +0.035 [0.015, 0.055] |
| BCN20000 | inside | −0.009 [−0.018, −0.001] | +0.060 [0.046, 0.075] |
| BCN20000 | outside | +0.028 [0.009, 0.046] | +0.061 [0.043, 0.079] |
| PAD-UFES-20 | inside | −0.064 [−0.094, −0.035] | −0.012 [−0.053, 0.027] |
| PAD-UFES-20 | outside | +0.016 [−0.022, 0.055] | +0.013 [−0.024, 0.051] |
| HAM10000 | inside | +0.004 [−0.006, 0.014] | +0.052 [0.038, 0.066] |
| HAM10000 | outside | −0.001 [−0.016, 0.013] | +0.042 [0.030, 0.054] |

### Table 9. Erasure alone and reweighting alone at every C, reversed test, mean of five splits (AUROC, 95 % interval) *

| Benchmark | C | Erasure alone (N1) | Reweighting alone (RW-all) | RW-all − N1 | Fitted in |
|---|---|---|---|---|---|
| ISIC 2018 | 0.01 | 0.696 [0.648, 0.740] | 0.851 [0.813, 0.885] | +0.155 [0.131, 0.181] | A88 |
| ISIC 2018 | 0.03 | 0.703 [0.656, 0.746] | 0.842 [0.804, 0.876] | +0.139 [0.116, 0.163] | A88 |
| ISIC 2018 | 0.1 | 0.699 [0.653, 0.742] | 0.833 [0.795, 0.866] | +0.134 [0.109, 0.159] | A88 |
| ISIC 2018 | 0.3 | 0.686 [0.640, 0.728] | 0.824 [0.787, 0.857] | +0.138 [0.112, 0.165] | A87 |
| ISIC 2018 | 1 | 0.662 [0.617, 0.706] | 0.814 [0.777, 0.848] | +0.152 [0.123, 0.180] | A87 |
| ISIC 2018 | 3 | 0.638 [0.592, 0.682] | 0.805 [0.767, 0.840] | +0.167 [0.136, 0.198] | A87 |
| ISIC 2018 | 10 | 0.615 [0.570, 0.659] | 0.796 [0.758, 0.832] | +0.181 [0.149, 0.214] | A87 |
| ISIC 2018 | 30 | 0.602 [0.557, 0.646] | 0.789 [0.750, 0.826] | +0.187 [0.152, 0.222] | A87 |
| ISIC 2019 | 0.01 | 0.782 [0.761, 0.802] | 0.803 [0.781, 0.823] | +0.020 [0.012, 0.028] | A88 |
| ISIC 2019 | 0.03 | 0.784 [0.763, 0.803] | 0.808 [0.786, 0.828] | +0.024 [0.016, 0.032] | A88 |
| ISIC 2019 | 0.1 | 0.779 [0.758, 0.799] | 0.812 [0.791, 0.832] | +0.033 [0.025, 0.041] | A88 |
| ISIC 2019 | 0.3 | 0.770 [0.749, 0.789] | 0.813 [0.792, 0.832] | +0.043 [0.035, 0.051] | A87 |
| ISIC 2019 | 1 | 0.756 [0.735, 0.776] | 0.807 [0.786, 0.826] | +0.051 [0.043, 0.059] | A87 |
| ISIC 2019 | 3 | 0.741 [0.720, 0.762] | 0.793 [0.773, 0.812] | +0.052 [0.044, 0.060] | A87 |
| ISIC 2019 | 10 | 0.729 [0.708, 0.749] | 0.771 [0.750, 0.790] | +0.042 [0.034, 0.049] | A87 |
| ISIC 2019 | 30 | 0.721 [0.701, 0.741] | 0.746 [0.725, 0.766] | +0.025 [0.018, 0.032] | A87 |

### Table 10. Unbiased ISIC 2019 test: classifiers of A87 (bias 1, split 1) *

| Classifier | AUROC (95 %) |
|---|---|
| Plain (N0) | 0.600 [0.562, 0.636] |
| Erasure alone (N1) | 0.755 [0.721, 0.786] |
| Reweighting alone (RW-all) | 0.810 [0.776, 0.840] |
| RW-all − N1 | +0.055 [0.040, 0.070]: above 0 |

1831 images.

<!-- END TABLES -->

## 6. Files

- Results: `results/extensions/last_checks_20261224/` (`results.csv`, `per_split.csv`, `verdict.json`, `choices.json`, `features.json`, `assignment.json`, `inventory.json`).
- Predictions: `results/predictions/A88_last_checks/` (public image names, labels, scores, anonymous group numbers).
- Code: `scripts/replication/extensions/last_checks/`; tests: `tests/extensions/last_checks/`.
- `python lx_run.py verify` rebuilds every number from the committed predictions; `python lx_report.py check` rebuilds the tables.
