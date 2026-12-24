# A86 report — mask against whole image on equal features, and one remedy at a time (2026-12-24)

**With the disc on the lesion, masking was not shown to help in any of the three data sets, and it was worse than the whole image in PAD-UFES-20. With the disc outside the lesion, masking protected in all three. Erasure alone and reweighting alone each reduced the harm of the disc in all three.**

All rows are "*": every image was used in earlier studies. All twelve registered tests are in Table 1.

## 1. Part 1: mask against whole image, equal features
Family M, reversed test, disc at the same position in training and test, 99.17 % intervals:

| Data set | Disc inside: mask / whole image | Difference | Disc outside: mask / whole image | Difference |
|---|---|---|---|---|
| BCN20000 | 0.449 / 0.460 | −0.011 [−0.032, 0.009] | 0.853 / 0.575 | +0.278 [0.240, 0.322] |
| PAD-UFES-20 | 0.430 / 0.569 | **−0.139 [−0.206, −0.078]** | 0.865 / 0.605 | +0.260 [0.189, 0.331] |
| HAM10000 | 0.655 / 0.650 | +0.005 [−0.018, 0.028] | 0.951 / 0.834 | +0.117 [0.094, 0.142] |

**Registered wording (section 4)**
- In BCN20000, no benefit of masking was shown. This does not mean "no difference".
- In PAD-UFES-20, masking was worse than the whole image.
- In HAM10000, no benefit of masking was shown. This does not mean "no difference".
- Disc outside: the claim that masking protects is kept for all three data sets.
- **"Masking gave no benefit" (disc inside) stays a general statement:** no data set has an interval above 0.

**Descriptive (95 %)**
- **Equal features change the picture for the disc inside.** With other features (section 0 of the protocol) the mask had looked better than the whole image in BCN20000 (0.450 against 0.387) and in HAM10000 (0.655 against 0.476). With the mask's own features these leads are gone.
- **Unmodified images:** the mask is not better anywhere. In PAD-UFES-20, trained with the disc inside, it is 0.041 [0.003, 0.078] lower.
- **Interaction of view and position:** larger for the mask than for the whole image, by +0.233 [0.208, 0.263] in BCN20000 and +0.346 [0.295, 0.400] in PAD-UFES-20. The registration lists it only for these two sets.
- **Visible discs only** (Table 4): the same three results with the disc inside, and the advantage of the mask with the disc outside stays (+0.157 to +0.282).

## 2. Part 2: one remedy at a time on disc-biased training
AUROC at the worse disc position, reversed test:

| Data set | T0 | Erasure alone | Reweighting alone | Balanced single view (C2) | T4 |
|---|---|---|---|---|---|
| BCN20000 | 0.524 | 0.776 | 0.733 | 0.872 | 0.880 |
| PAD-UFES-20 | 0.574 | 0.768 | 0.724 | 0.905 | 0.914 |
| HAM10000 | 0.733 | 0.852 | 0.847 | 0.956 | 0.961 |

Family R, 99.17 % intervals:

| Data set | Erasure − T0 | Reweighting − T0 |
|---|---|---|
| BCN20000 | +0.252 [0.217, 0.291] | +0.209 [0.179, 0.242] |
| PAD-UFES-20 | +0.194 [0.142, 0.243] | +0.150 [0.109, 0.195] |
| HAM10000 | +0.119 [0.100, 0.139] | +0.114 [0.095, 0.135] |

**Registered wording (section 4)**
- Erasure alone also reduced the harm of the disc in BCN20000, PAD-UFES-20 and HAM10000.
- Reweighting alone also reduced the harm of the disc in BCN20000, PAD-UFES-20 and HAM10000.
- **The heading "Balanced copies helped against the disc, label erasure against natural artifacts" has to be changed:** both remedies are above T0 in three data sets, and the rule asks for two.

**Descriptive (95 %)**
- **Neither remedy alone reaches balanced copies.** Erasure is 0.097 to 0.137 and reweighting 0.109 to 0.180 below the balanced single view; all six intervals are below 0. The same holds against T4 (Table 6).
- **Erasure against reweighting:** reweighting is 0.043 lower in BCN20000 and in PAD-UFES-20 (intervals below 0). In HAM10000 no difference was shown (−0.005 [−0.014, 0.004]).
- **Part of the harm remains:** both remedies stay 0.08 to 0.16 below their own AUROC on unmodified images.
- **Limit of the selection:** the validation images of E0 and R0 carry the same link between disc and label as the training images, as registered. This may choose settings that do not favour the remedy. Reweighting chose the largest C (30) in six of seven splits.
- Both remedies use the label "disc present or not", which is known here because the disc was added by us.

## 3. Checks and differences from the protocol
- **Failed settings:** none, in 14 selections.
- **Missing files:** the saved A1 predictions of BCN20000 and PAD-UFES-20, the T0 and C2 predictions of all sets, and the masked-view features were on an earlier machine that no longer exists. They were rebuilt with the original code at the recorded settings.
- **Difference 1:** the registered check (saved A1 predictions, tolerance 1e-9) was possible only for HAM10000, where it passes. For the rebuilt classifiers a limit of 0.01 AUROC was fixed before any comparison. All 30 cells pass (Table 8). **One passes only just:** the mask trained with the disc outside in PAD-UFES-20 has 0.8652, recorded 0.8552 (difference 0.00999). The registered difference in that cell is +0.260.
- **Difference 2:** BCN20000 and PAD-UFES-20 use lesion masks of the retrained U-Net, so a few images differ from the first study (BCN20000 9,688 to 9,705 training images per split, recorded 9,699 to 9,715; PAD-UFES-20 1,515 training and 330 test images, recorded 1,513 and 329). Within this study every classifier uses the same images. HAM10000 uses the official masks and the corrected rows (amendment 16) and equals the record.
- **Difference 3:** A8's rule that stops an arm when more than half of its settings fail was not used, because section 6 has its own rule. No setting failed, so it had no effect.
- **An error of ours, corrected before any new score:** the glue code first hashed the HAM10000 names with their file ending, so T0 placed other images inside and outside (0.7448, recorded 0.7332). After the correction T0 and C2 equal the record. The limit was not changed.
- **What the encoder sees:** the encoder reads the centre crop of an image. In HAM10000, 852 of 3,255 discs outside the lesion do not change the whole-image features at all. The main result of HAM10000 with the disc outside is therefore cautious; with visible discs only it is +0.157 [0.134, 0.180].
- **Order:** feature hashes pushed at 14:00 UTC, `choices.json` verified on the remote at 14:27:10 (sha256 `2dbbb9a5…`), both start markers 14:27:25. Nothing was changed after the first score.
- **Bootstrap:** 10,000 of 10,000 draws valid in every row. Statistics recomputed from the published predictions: identical.
- HIBA is not part of this study; its comparison on equal features is in A83.

## 4. All tables
Outside of Table 1, intervals are 95 % and descriptive. "First" and "Second" in Table 1 are the two classifiers in the order of the test's name. E0 is erasure alone, R0 is reweighting alone.

<!-- TABLES -->

### Table 1. All twelve registered tests *

| Set | Test | First | Second | Difference | 99.17 % interval | Interval | Registered wording |
|---|---|---|---|---|---|---|---|
| BCN20000 | mask - whole image, disc inside | 0.449 | 0.460 | −0.011 | [−0.032, 0.009] | includes 0 | In BCN20000, no benefit of masking was shown |
| BCN20000 | mask - whole image, disc outside | 0.853 | 0.575 | +0.278 | [0.240, 0.322] | above 0 | disc outside: the claim that masking protects is kept for BCN20000 |
| PAD-UFES-20 | mask - whole image, disc inside | 0.430 | 0.569 | −0.139 | [−0.206, −0.078] | **below 0** | In PAD-UFES-20, masking was worse than the whole image |
| PAD-UFES-20 | mask - whole image, disc outside | 0.865 | 0.605 | +0.260 | [0.189, 0.331] | above 0 | disc outside: the claim that masking protects is kept for PAD-UFES-20 |
| HAM10000 | mask - whole image, disc inside | 0.655 | 0.650 | +0.005 | [−0.018, 0.028] | includes 0 | In HAM10000, no benefit of masking was shown |
| HAM10000 | mask - whole image, disc outside | 0.951 | 0.834 | +0.117 | [0.094, 0.142] | above 0 | disc outside: the claim that masking protects is kept for HAM10000 |
| BCN20000 | E0 - T0, worse position | 0.776 | 0.524 | +0.252 | [0.217, 0.291] | above 0 | Erasure alone also reduced the harm of the disc in BCN20000 |
| BCN20000 | R0 - T0, worse position | 0.733 | 0.524 | +0.209 | [0.179, 0.242] | above 0 | Reweighting alone also reduced the harm of the disc in BCN20000 |
| PAD-UFES-20 | E0 - T0, worse position | 0.768 | 0.574 | +0.194 | [0.142, 0.243] | above 0 | Erasure alone also reduced the harm of the disc in PAD-UFES-20 |
| PAD-UFES-20 | R0 - T0, worse position | 0.724 | 0.574 | +0.150 | [0.109, 0.195] | above 0 | Reweighting alone also reduced the harm of the disc in PAD-UFES-20 |
| HAM10000 | E0 - T0, worse position | 0.852 | 0.733 | +0.119 | [0.100, 0.139] | above 0 | Erasure alone also reduced the harm of the disc in HAM10000 |
| HAM10000 | R0 - T0, worse position | 0.847 | 0.733 | +0.114 | [0.095, 0.135] | above 0 | Reweighting alone also reduced the harm of the disc in HAM10000 |

### Table 2. Mask against whole image, reversed test (AUROC, 95 % interval) *

| Set | Disc | Mask | Whole image | Mask, unmodified images | Whole image, unmodified images | Mask − whole image, unmodified (95 %) |
|---|---|---|---|---|---|---|
| BCN20000 | inside | 0.449 [0.397, 0.493] | 0.460 [0.408, 0.504] | 0.852 [0.821, 0.877] | 0.862 [0.830, 0.886] | −0.009 [−0.021, 0.002] |
| BCN20000 | outside | 0.853 [0.821, 0.879] | 0.575 [0.523, 0.618] | 0.853 [0.821, 0.879] | 0.857 [0.826, 0.883] | −0.004 [−0.021, 0.012] |
| PAD-UFES-20 | inside | 0.430 [0.362, 0.497] | 0.569 [0.503, 0.635] | 0.842 [0.795, 0.886] | 0.883 [0.839, 0.921] | −0.041 [−0.078, −0.003] |
| PAD-UFES-20 | outside | 0.865 [0.821, 0.905] | 0.605 [0.538, 0.671] | 0.865 [0.821, 0.905] | 0.889 [0.847, 0.926] | −0.023 [−0.057, 0.010] |
| HAM10000 | inside | 0.655 [0.624, 0.685] | 0.650 [0.618, 0.680] | 0.942 [0.929, 0.955] | 0.938 [0.925, 0.951] | +0.004 [−0.005, 0.013] |
| HAM10000 | outside | 0.951 [0.939, 0.963] | 0.834 [0.810, 0.856] | 0.951 [0.939, 0.963] | 0.950 [0.938, 0.961] | +0.001 [−0.007, 0.009] |

### Table 3. Each classifier at both test positions *

| Set | Classifier | Test: disc inside | Test: disc outside | Outside − inside (95 %) |
|---|---|---|---|---|
| BCN20000 | Mask, trained with the disc inside | 0.449 [0.397, 0.493] | 0.852 [0.821, 0.877] | +0.403 [0.374, 0.436] |
| BCN20000 | Whole image, trained with the disc inside | 0.460 [0.408, 0.504] | 0.603 [0.555, 0.643] | +0.143 [0.131, 0.156] |
| BCN20000 | Mask, trained with the disc outside | 0.902 [0.877, 0.922] | 0.853 [0.821, 0.879] | −0.049 [−0.059, −0.040] |
| BCN20000 | Whole image, trained with the disc outside | 0.650 [0.600, 0.691] | 0.575 [0.523, 0.618] | −0.076 [−0.085, −0.067] |
| PAD-UFES-20 | Mask, trained with the disc inside | 0.430 [0.362, 0.497] | 0.842 [0.795, 0.886] | +0.412 [0.360, 0.467] |
| PAD-UFES-20 | Whole image, trained with the disc inside | 0.569 [0.503, 0.635] | 0.636 [0.570, 0.700] | +0.067 [0.050, 0.086] |
| PAD-UFES-20 | Mask, trained with the disc outside | 0.884 [0.842, 0.920] | 0.865 [0.821, 0.905] | −0.018 [−0.032, −0.007] |
| PAD-UFES-20 | Whole image, trained with the disc outside | 0.623 [0.557, 0.686] | 0.605 [0.538, 0.671] | −0.017 [−0.036, 0.001] |

| Set | Interaction (95 %) | Mask | Whole image | Mask − whole image |
|---|---|---|---|---|
| BCN20000 | loss when trained inside − loss when trained outside | +0.452 [0.418, 0.490] | +0.218 [0.202, 0.236] | +0.233 [0.208, 0.263] |
| PAD-UFES-20 | loss when trained inside − loss when trained outside | +0.431 [0.374, 0.490] | +0.085 [0.070, 0.101] | +0.346 [0.295, 0.400] |

### Table 4. Only marked images whose disc is at least half visible at both positions *

| Set | Marked images kept | Disc | Mask | Whole image | Mask − whole image (95 %) |
|---|---|---|---|---|---|
| BCN20000 | 3982 of 4386 | inside | 0.446 | 0.460 | −0.014 [−0.030, 0.001] |
| BCN20000 | 3982 of 4386 | outside | 0.853 | 0.571 | +0.282 [0.254, 0.315] |
| PAD-UFES-20 | 159 of 171 | inside | 0.416 | 0.556 | −0.141 [−0.190, −0.092] |
| PAD-UFES-20 | 159 of 171 | outside | 0.862 | 0.590 | +0.272 [0.216, 0.329] |
| HAM10000 | 550 of 1092 | inside | 0.653 | 0.656 | −0.003 [−0.023, 0.017] |
| HAM10000 | 550 of 1092 | outside | 0.951 | 0.794 | +0.157 [0.134, 0.180] |

### Table 5. One remedy at a time on T0's training (AUROC, 95 % interval) *

| Set | Classifier | Worse position | Disc inside | Disc outside | Unmodified |
|---|---|---|---|---|---|
| BCN20000 | T0 | 0.524 [0.470, 0.569] | 0.524 [0.470, 0.569] | 0.571 [0.520, 0.613] | 0.866 [0.835, 0.890] |
| BCN20000 | Erasure alone | 0.776 [0.742, 0.803] | 0.776 [0.742, 0.803] | 0.785 [0.751, 0.812] | 0.852 [0.823, 0.876] |
| BCN20000 | Reweighting alone | 0.733 [0.692, 0.766] | 0.733 [0.692, 0.766] | 0.752 [0.713, 0.783] | 0.859 [0.830, 0.881] |
| BCN20000 | Balanced single view | 0.872 [0.844, 0.896] | 0.873 [0.844, 0.897] | 0.872 [0.844, 0.896] | 0.872 [0.843, 0.895] |
| BCN20000 | T4 | 0.880 [0.853, 0.902] | 0.881 [0.854, 0.902] | 0.880 [0.853, 0.902] | 0.880 [0.853, 0.902] |
| PAD-UFES-20 | T0 | 0.574 [0.508, 0.639] | 0.574 [0.508, 0.639] | 0.598 [0.532, 0.663] | 0.896 [0.856, 0.931] |
| PAD-UFES-20 | Erasure alone | 0.768 [0.708, 0.818] | 0.769 [0.711, 0.820] | 0.768 [0.709, 0.820] | 0.883 [0.841, 0.919] |
| PAD-UFES-20 | Reweighting alone | 0.724 [0.662, 0.781] | 0.732 [0.671, 0.787] | 0.724 [0.662, 0.781] | 0.884 [0.843, 0.921] |
| PAD-UFES-20 | Balanced single view | 0.905 [0.866, 0.939] | 0.911 [0.875, 0.942] | 0.905 [0.866, 0.939] | 0.913 [0.876, 0.945] |
| PAD-UFES-20 | T4 | 0.914 [0.878, 0.945] | 0.914 [0.879, 0.945] | 0.916 [0.880, 0.948] | 0.915 [0.879, 0.947] |
| HAM10000 | T0 | 0.733 [0.703, 0.762] | 0.733 [0.703, 0.762] | 0.810 [0.786, 0.834] | 0.949 [0.936, 0.960] |
| HAM10000 | Erasure alone | 0.852 [0.831, 0.872] | 0.852 [0.831, 0.872] | 0.887 [0.868, 0.904] | 0.947 [0.934, 0.959] |
| HAM10000 | Reweighting alone | 0.847 [0.824, 0.869] | 0.847 [0.824, 0.869] | 0.888 [0.869, 0.906] | 0.944 [0.931, 0.956] |
| HAM10000 | Balanced single view | 0.956 [0.945, 0.967] | 0.956 [0.945, 0.967] | 0.961 [0.950, 0.970] | 0.958 [0.947, 0.968] |
| HAM10000 | T4 | 0.961 [0.950, 0.970] | 0.961 [0.951, 0.971] | 0.961 [0.951, 0.971] | 0.962 [0.951, 0.971] |

### Table 6. Differences at the worse disc position *

| Set | Erasure − T0 | Reweighting − T0 | Reweighting − erasure | Erasure − balanced single view | Reweighting − balanced single view | Erasure − T4 | Reweighting − T4 |
|---|---|---|---|---|---|---|---|
| BCN20000 | +0.252 [0.227, 0.281] | +0.209 [0.187, 0.233] | −0.043 [−0.057, −0.032] | −0.097 [−0.112, −0.083] | −0.140 [−0.161, −0.122] | −0.104 [−0.120, −0.090] | −0.147 [−0.170, −0.128] |
| PAD-UFES-20 | +0.194 [0.155, 0.229] | +0.150 [0.119, 0.183] | −0.043 [−0.061, −0.022] | −0.137 [−0.177, −0.106] | −0.180 [−0.222, −0.144] | −0.146 [−0.187, −0.114] | −0.190 [−0.232, −0.152] |
| HAM10000 | +0.119 [0.105, 0.134] | +0.114 [0.099, 0.130] | −0.005 [−0.014, 0.004] | −0.104 [−0.119, −0.091] | −0.109 [−0.126, −0.093] | −0.109 [−0.124, −0.094] | −0.114 [−0.131, −0.097] |

95 % intervals; the registered 99.17 % intervals of the first two columns are in Table 1.

### Table 7. Chosen settings (by split)

| Set | Whole image, inside (α/C) | Whole image, outside (α/C) | Erasure (C) | Reweighting (C) | Failed settings |
|---|---|---|---|---|---|
| BCN20000 | 1/3; 0.5/10; 1/0.3; 1/3; 1/3 | 1/3; 0.5/30; 0.5/3; 0.5/30; 0.5/10 | 10; 1; 30; 30; 3 | 30; 10; 30; 30; 30 | 0 |
| PAD-UFES-20 | 0.5/30 | 1/10 | 30 | 30 | 0 |
| HAM10000 | 0.5/30 | 0.5/30 | 10 | 30 | 0 |

### Table 8. Older classifiers: recorded and rebuilt AUROC

| Set | Classifier | Test images | Recorded | Rebuilt | Difference |
|---|---|---|---|---|---|
| BCN20000 | A1-in | unmodified | 0.8488 | 0.8521 | +0.0033 |
| BCN20000 | A1-in | disc inside | 0.4505 | 0.4488 | −0.0017 |
| BCN20000 | A1-out | unmodified | 0.8523 | 0.8531 | +0.0008 |
| BCN20000 | A1-out | disc outside | 0.8523 | 0.8531 | +0.0008 |
| PAD-UFES-20 | A1-in | unmodified | 0.8415 | 0.8422 | +0.0007 |
| PAD-UFES-20 | A1-in | disc inside | 0.4242 | 0.4299 | +0.0057 |
| PAD-UFES-20 | A1-out | unmodified | 0.8552 | 0.8652 | +0.0100 |
| PAD-UFES-20 | A1-out | disc outside | 0.8552 | 0.8652 | +0.0100 |
| HAM10000 | A1-in | unmodified | 0.9425 | 0.9425 | +0.0000 |
| HAM10000 | A1-in | disc inside | 0.6545 | 0.6545 | −0.0000 |
| HAM10000 | A1-out | unmodified | 0.9513 | 0.9513 | +0.0000 |
| HAM10000 | A1-out | disc outside | 0.9513 | 0.9513 | +0.0000 |
| BCN20000 | T0 | unmodified | 0.8657 | 0.8662 | +0.0006 |
| BCN20000 | T0 | disc inside | 0.5254 | 0.5240 | −0.0014 |
| BCN20000 | T0 | disc outside | 0.5716 | 0.5711 | −0.0005 |
| BCN20000 | C2 | unmodified | 0.8750 | 0.8718 | −0.0031 |
| BCN20000 | C2 | disc inside | 0.8746 | 0.8731 | −0.0015 |
| BCN20000 | C2 | disc outside | 0.8748 | 0.8724 | −0.0024 |
| PAD-UFES-20 | T0 | unmodified | 0.8961 | 0.8959 | −0.0001 |
| PAD-UFES-20 | T0 | disc inside | 0.5694 | 0.5739 | +0.0046 |
| PAD-UFES-20 | T0 | disc outside | 0.6012 | 0.5977 | −0.0035 |
| PAD-UFES-20 | C2 | unmodified | 0.9124 | 0.9132 | +0.0008 |
| PAD-UFES-20 | C2 | disc inside | 0.9084 | 0.9106 | +0.0022 |
| PAD-UFES-20 | C2 | disc outside | 0.9102 | 0.9047 | −0.0056 |
| HAM10000 | T0 | unmodified | 0.9487 | 0.9487 | +0.0000 |
| HAM10000 | T0 | disc inside | 0.7332 | 0.7332 | +0.0000 |
| HAM10000 | T0 | disc outside | 0.8104 | 0.8104 | +0.0000 |
| HAM10000 | C2 | unmodified | 0.9576 | 0.9576 | +0.0000 |
| HAM10000 | C2 | disc inside | 0.9564 | 0.9564 | −0.0000 |
| HAM10000 | C2 | disc outside | 0.9606 | 0.9606 | +0.0000 |

<!-- END TABLES -->
