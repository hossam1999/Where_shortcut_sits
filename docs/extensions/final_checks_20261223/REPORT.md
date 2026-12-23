# A83 — Four last checks (FINALCHK-20261223-v1)

Every row is "*". Protocol: `PROTOCOL.md`; log: `STATUS.md`. All settings were frozen and verified on the remote before any test score (`5e4fefc`). Each part was scored once (markers 2026-12-23 19:55:09 to 19:56:28 UTC). Primary intervals are 99.17 % (Bonferroni, six tests); all others are 95 % and unadjusted.

**C1 and C3 support the paper. C2 shows no benefit of the mask. C4 goes against erasure in both benchmarks. C5 has no verdict.**

| Test | Estimate [99.17 % interval] | Registered wording |
|---|---|---|
| C1. Disc outside, mask − whole image (HIBA) | **+0.110** [0.078, 0.150] | "With the disc outside, masking protected the classifier compared with the whole image" |
| C2. Disc inside, mask − whole image (HIBA) | **−0.046** [−0.095, 0.002] | "With the disc inside, masking gave no benefit" |
| C3. Interaction at link 70/30 (HIBA) | **+0.095** [0.074, 0.123] | "The effect was also present with a weaker link (70/30)" |
| C4a. Erasure (N1) − balancing all artifacts (RW-all), ISIC 2018 | **−0.129** [−0.166, −0.092] | "Balancing was better than erasure"; the paper recommends balancing there |
| C4b. The same, ISIC 2019, bias 1 | **−0.021** [−0.031, −0.011] | "Balancing was better than erasure"; the paper recommends balancing there |
| C5. Interaction with natural hair, weighted | +0.509 [0.444, 0.574] | **No verdict:** the balance rule failed in 5 of 5 folds |

## What each result means for the paper
- **C1: the claim that masks protect stays, for the disc outside.** It is above 0 in every fold (0.082 to 0.153). In 437 of 1,219 images the encoder's crop removes the outside disc, so the whole-image classifier cannot see it there. Where the disc is at least half visible in both positions, the difference is larger: 0.183 [0.148, 0.223].
- **C2: with the disc inside, the mask did not help.** The estimate is below 0 and the unadjusted 95 % interval excludes 0 (−0.081 to −0.010), but the registered interval does not. "Worse" may not be claimed. Both classifiers are close to chance there (0.467 with the mask, 0.512 without).
- **C3: the effect does not need a 90/10 link.** It is above 0 in all 25 combinations of fold and assignment at 70/30, and it falls with the link: 0.389 (90/10), 0.205 (80/20), 0.095 (70/30), 0.035 (60/40), −0.002 (50/50). At 70/30 it is about a quarter of its size at 90/10.
- **A74's random assignment was on the high side.** Its interaction is 0.417; over five assignments the mean is 0.389 (0.354 to 0.423). The paper should give both.
- **C4: reweighting with the same artifact labels beat erasure in all ten splits.** RW-all reached 0.815 against 0.686 (ISIC 2018) and 0.746 against 0.726 (ISIC 2019). T4 also loses to it (−0.126 and −0.022, both 95 % intervals below 0). The gain is large in ISIC 2018 and small in ISIC 2019. Both RW-all and N1 need the labels of all artifacts in training.
- **Erasure was better than the training-set methods that know hair only** (RW-hair, SUB-hair, DRO-hair), by 0.117 to 0.270. This is not a like-for-like comparison: erasure uses all artifact labels, these use one.
- **C5: whether the hair effect survives balancing for age, sex and body site stays open.** The registered consequence for "not shown" does not apply, but nor does the wording "remained after balancing". The paper must not claim balance.

## Do not cite LLR-hair's 0.983 in ISIC 2018 as robustness
In the ISIC 2018 trap sets the **validation** sets carry the reversed links of the **test** sets (hair in melanoma / other: training 0.41 / 0.72, validation 0.75 / 0.39, test 0.75 / 0.33). LLR-hair fits its new head on validation images, so it learns the test's own shortcut. A model that sees only the seven artifact labels, fitted on validation, reaches a test AUROC of **1.0**. No image is shared between the sets. LLR-hair was also fitted there on only 20 to 44 images. In ISIC 2019, where validation has the training links, it scores 0.535, below N0.

The same check was made for RW-all (`artifact_check.csv`; **added after scoring**, no image model involved):
- **ISIC 2018:** artifact labels alone, fitted on the training set with RW-all's weights, give 0.11 in the test. They still mislead, so RW-all's 0.815 does not come from them.
- **ISIC 2019:** the same gives 0.67, but with almost no weight on the artifacts (spread of the scores 0.24 log-odds, against 2.5 without the weights). A small part of the 0.021 could come from there; this was not separated.
- In ISIC 2018 every method, N0, N1, T4 and RW-all alike, chose its C on these reversed validation sets. This is how the benchmark is built.

## Part 4: why there is no verdict, and what the numbers show
- **The weights could not balance the groups.** The 90/10 link leaves 16 to 19 melanomas without hair in a training set and 5 to 10 melanomas with hair in a reversed test set. The largest remaining difference is 0.20 to 0.90 in training and 0.55 to 1.38 in the reversed tests; the limit is 0.15. In 76 of the 157 categories above the limit, one side has no image at all. The other two limits were met. This was known and logged before any score, and no limit or category was changed.
- **The numbers hardly moved** (before → after weighting): interaction with PanDerm-L 0.507 → 0.509, DermLIP 0.548 → 0.561, DINOv2-L 0.559 → 0.564; masked minus whole-image interaction (PanDerm-L) 0.139 → 0.133.
- **The mask, trained and tested with hair outside: 0.549 before, 0.541 [0.498, 0.582] after.** It did not rise. Because the balance failed, this does not show that age, sex and body site play no part.

## Always stated with these results
- All images had been used and scored in this project before. For C2 to C4 earlier results were known, and the author had said that C2, C4 and C5 might go against the paper.
- Parts 1 and 2 use an added grey disc on one cohort (HIBA) and one encoder. The disc's links are made by design and are not clinical prevalence.
- In ISIC 2019, 41 to 43 % of the released test images show a lesion that is also in training (A77). Artifact labels there are a classifier's probabilities above 0.6, not hand labels.
- MSKCC is not used.

## Deviations and technical notes
- **No deviation from the protocol** in images, folds, settings, tests or statistics. How open points were read was logged before any weight, fit or score (`STATUS.md`).
- RW-all in ISIC 2018: in the melanoma images of all five splits the raking stops after 200 rounds with a remaining difference of 0.09, because some artifact combinations are missing. In ISIC 2019 it reaches every margin.
- Before scoring: 31 committed numbers of A74, A75, A77 and A79 were reproduced; equal weights gave all 30 frozen classifiers tested back bit for bit; link 90/10 with A74's assignment gave A74's ten classifiers and its interaction (tolerance 1e-6).
- 370 selections, no failed setting, no baseline that could not be fitted. 16 tests pass.
- **What the repository cannot rebuild:** Part 4's weights per image depend on age, sex and body site and are not committed. Its intervals can be rebuilt from the committed bootstrap draws (`part4_draws.npz`), not from the predictions alone. The weights can be made again from ISIC's public metadata (sha256 in `balance_rule.json`), the lesion masks and the code.
- In the Part 4 table, "rev" is the test set with the reversed link and "corr" the one with the training link; inside / outside is the place of the hair.

### The six primary tests

| Label | Test | Estimate [99.17 % interval] | Valid draws | Result |
|---|---|---|---|---|
| * | C1: AUROC(mask) - AUROC(whole image), disc outside at training and test | +0.110 [0.078, 0.150] | 10,000 | With the disc outside, masking protected the classifier compared with the whole image |
| * | C2: AUROC(mask) - AUROC(whole image), disc inside at training and test | -0.046 [-0.095, 0.002] | 10,000 | With the disc inside, masking gave no benefit |
| * | C3: I, link 70/30, mean of five assignments | +0.095 [0.074, 0.123] | 10,000 | The effect was also present with a weaker link (70/30) |
| * | C4a: N1 (erasure alone) - RW-all, mean of five splits (ISIC 2018) | -0.129 [-0.166, -0.092] | 10,000 | Balancing was better than erasure (ISIC 2018) |
| * | C4b: N1 (erasure alone) - RW-all, mean of five splits (ISIC 2019, bias 1) | -0.021 [-0.031, -0.011] | 10,000 | Balancing was better than erasure (ISIC 2019, bias 1) |
| * | C5: I = interaction of M0 | +0.509 [0.444, 0.574] | 10,000 | No verdict: 5 of 5 folds failed the balance rule |

### Part 1: the mask against the whole image, HIBA [95 % interval]

| Label | Quantity | all test images (1,219 images) | discs at least half visible in both positions (647 images) |
|---|---|---|---|
| * | C1: AUROC(mask) - AUROC(whole image), disc outside at training and test | 0.110 [0.086, 0.140] | 0.183 [0.148, 0.223] |
| * | C2: AUROC(mask) - AUROC(whole image), disc inside at training and test | -0.046 [-0.081, -0.010] | -0.037 [-0.075, -0.001] |
| * | loss of A1-in | 0.417 [0.374, 0.464] | 0.408 [0.363, 0.457] |
| * | loss of A1-out | -0.000 [-0.005, 0.005] | -0.003 [-0.009, 0.003] |
| * | loss of B1-in | 0.179 [0.151, 0.211] | 0.019 [0.001, 0.039] |
| * | loss of B1-out | 0.012 [-0.002, 0.027] | -0.081 [-0.100, -0.064] |
| * | I of the whole-image classifier (B1) | 0.167 [0.145, 0.192] | 0.100 [0.081, 0.123] |
| * | I of the masked classifier (A1) | 0.417 [0.373, 0.465] | 0.412 [0.365, 0.461] |
| * | I(A1) - I(B1) | 0.250 [0.216, 0.288] | 0.311 [0.271, 0.355] |
| * | A1-in, disc outside | 0.884 [0.843, 0.911] | 0.901 [0.865, 0.929] |
| * | A1-in, disc inside | 0.467 [0.399, 0.523] | 0.493 [0.426, 0.552] |
| * | A1-in, unmodified | 0.884 [0.843, 0.911] | 0.901 [0.865, 0.929] |
| * | A1-out, disc outside | 0.904 [0.868, 0.928] | 0.914 [0.881, 0.940] |
| * | A1-out, disc inside | 0.904 [0.868, 0.930] | 0.917 [0.883, 0.943] |
| * | A1-out, unmodified | 0.904 [0.868, 0.928] | 0.914 [0.881, 0.940] |
| * | B1-in, disc outside | 0.692 [0.630, 0.738] | 0.550 [0.483, 0.607] |
| * | B1-in, disc inside | 0.512 [0.440, 0.571] | 0.530 [0.463, 0.590] |
| * | B1-in, unmodified | 0.874 [0.834, 0.903] | 0.872 [0.831, 0.905] |
| * | B1-out, disc outside | 0.794 [0.741, 0.832] | 0.732 [0.673, 0.780] |
| * | B1-out, disc inside | 0.782 [0.727, 0.821] | 0.813 [0.764, 0.852] |
| * | B1-out, unmodified | 0.897 [0.860, 0.922] | 0.904 [0.868, 0.931] |

### Part 1: at threshold 0.5, all test images [95 % interval]

| Label | Classifier and test images | balanced accuracy at 0.5 | sensitivity at 0.5 | specificity at 0.5 |
|---|---|---|---|---|
| * | A1-in, disc outside | 0.580 [0.551, 0.612] | 0.166 [0.106, 0.230] | 0.995 [0.990, 0.999] |
| * | A1-in, disc inside | 0.532 [0.493, 0.568] | 0.233 [0.165, 0.304] | 0.832 [0.796, 0.859] |
| * | A1-in, unmodified | 0.580 [0.551, 0.612] | 0.166 [0.106, 0.230] | 0.995 [0.990, 0.999] |
| * | A1-out, disc outside | 0.714 [0.669, 0.758] | 0.456 [0.368, 0.546] | 0.972 [0.957, 0.983] |
| * | A1-out, disc inside | 0.716 [0.671, 0.761] | 0.451 [0.362, 0.541] | 0.981 [0.971, 0.990] |
| * | A1-out, unmodified | 0.714 [0.669, 0.758] | 0.456 [0.368, 0.546] | 0.972 [0.957, 0.983] |
| * | B1-in, disc outside | 0.559 [0.527, 0.591] | 0.171 [0.111, 0.235] | 0.947 [0.930, 0.961] |
| * | B1-in, disc inside | 0.529 [0.493, 0.563] | 0.212 [0.148, 0.279] | 0.845 [0.813, 0.870] |
| * | B1-in, unmodified | 0.573 [0.543, 0.604] | 0.150 [0.092, 0.213] | 0.995 [0.990, 0.999] |
| * | B1-out, disc outside | 0.627 [0.589, 0.666] | 0.311 [0.239, 0.391] | 0.942 [0.922, 0.958] |
| * | B1-out, disc inside | 0.628 [0.590, 0.666] | 0.332 [0.260, 0.408] | 0.924 [0.901, 0.942] |
| * | B1-out, unmodified | 0.637 [0.601, 0.676] | 0.290 [0.220, 0.368] | 0.984 [0.974, 0.992] |

### Part 2: link strength, HIBA, masked classifier, mean of five assignments [95 % interval]

| Label | Link in training (disc in melanoma / other) | I | Smallest and largest of the five assignments | SD over assignments | Loss, trained inside | Loss, trained outside |
|---|---|---|---|---|---|---|
| * | 50/50 | -0.002 [-0.006, 0.002] | -0.018 to 0.018 | 0.013 | -0.003 [-0.006, -0.000] | -0.001 [-0.005, 0.003] |
| * | 60/40 | 0.035 [0.028, 0.045] | 0.019 to 0.061 | 0.016 | 0.034 [0.027, 0.042] | -0.001 [-0.005, 0.003] |
| * | 70/30 | 0.095 [0.080, 0.116] | 0.067 to 0.143 | 0.029 | 0.094 [0.079, 0.114] | -0.001 [-0.005, 0.003] |
| * | 80/20 | 0.205 [0.179, 0.238] | 0.179 to 0.230 | 0.021 | 0.204 [0.178, 0.236] | -0.001 [-0.005, 0.003] |
| * | 90/10 | 0.389 [0.353, 0.428] | 0.354 to 0.423 | 0.030 | 0.388 [0.353, 0.426] | -0.001 [-0.005, 0.003] |

### Part 3: ISIC 2018, reversed test sets [95 % interval]

| Label | Method | AUROC, mean of five splits | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | N1 minus this | T4 minus this | This minus N0 |
|---|---|---|---|---|---|---|---|---|---|---|
| * | N0 | 0.455 [0.406, 0.505] | 0.442 | 0.470 | 0.437 | 0.479 | 0.450 |  |  |  |
| * | N1 | 0.686 [0.642, 0.728] | 0.682 | 0.692 | 0.672 | 0.702 | 0.681 |  |  |  |
| * | T4 | 0.689 [0.645, 0.731] | 0.685 | 0.689 | 0.674 | 0.708 | 0.688 |  |  |  |
| * | RW-all | 0.815 [0.778, 0.849] | 0.817 | 0.824 | 0.819 | 0.785 | 0.830 | -0.129 [-0.157, -0.102] | -0.126 [-0.154, -0.098] | +0.359 [0.326, 0.393] |
| * | RW-hair | 0.457 [0.407, 0.506] | 0.439 | 0.472 | 0.441 | 0.480 | 0.451 | +0.229 [0.197, 0.263] | +0.232 [0.198, 0.267] | +0.001 [-0.004, 0.007] |
| * | SUB-hair | 0.415 [0.367, 0.465] | 0.397 | 0.445 | 0.399 | 0.407 | 0.427 | +0.270 [0.235, 0.307] | +0.273 [0.236, 0.311] | -0.040 [-0.064, -0.016] |
| * | DRO-hair | 0.457 [0.407, 0.507] | 0.439 | 0.472 | 0.441 | 0.480 | 0.451 | +0.229 [0.197, 0.263] | +0.232 [0.198, 0.267] | +0.001 [-0.004, 0.007] |
| * | LLR-hair | 0.983 [0.976, 0.989] | 0.989 | 0.980 | 0.980 | 0.984 | 0.983 | -0.297 [-0.340, -0.256] | -0.295 [-0.338, -0.252] | +0.528 [0.477, 0.578] |

### Part 3: ISIC 2019, bias 1, reversed test sets [95 % interval]

| Label | Method | AUROC, mean of five splits | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | N1 minus this | T4 minus this | This minus N0 |
|---|---|---|---|---|---|---|---|---|---|---|
| * | N0 | 0.570 [0.546, 0.594] | 0.570 | 0.594 | 0.542 | 0.577 | 0.568 |  |  |  |
| * | N1 | 0.726 [0.705, 0.745] | 0.726 | 0.723 | 0.731 | 0.712 | 0.735 |  |  |  |
| * | T4 | 0.724 [0.703, 0.744] | 0.726 | 0.729 | 0.730 | 0.705 | 0.732 |  |  |  |
| * | RW-all | 0.746 [0.725, 0.766] | 0.754 | 0.745 | 0.749 | 0.727 | 0.756 | -0.021 [-0.028, -0.013] | -0.022 [-0.030, -0.014] | +0.176 [0.166, 0.186] |
| * | RW-hair | 0.608 [0.585, 0.630] | 0.615 | 0.616 | 0.593 | 0.599 | 0.619 | +0.117 [0.110, 0.125] | +0.116 [0.108, 0.125] | +0.038 [0.033, 0.043] |
| * | SUB-hair | 0.569 [0.546, 0.592] | 0.560 | 0.577 | 0.546 | 0.589 | 0.571 | +0.157 [0.145, 0.168] | +0.156 [0.144, 0.167] | -0.002 [-0.010, 0.007] |
| * | DRO-hair | 0.600 [0.576, 0.622] | 0.595 | 0.615 | 0.592 | 0.599 | 0.596 | +0.126 [0.118, 0.134] | +0.125 [0.116, 0.134] | +0.029 [0.025, 0.034] |
| * | LLR-hair | 0.535 [0.513, 0.557] | 0.540 | 0.545 | 0.475 | 0.613 | 0.502 | +0.191 [0.175, 0.206] | +0.189 [0.175, 0.204] | -0.035 [-0.049, -0.022] |

### Part 4: natural hair, ISIC 2019, weighted for source, lesion area, age, sex and body site [95 % interval]

**Folds that failed the balance rule: 5 of 5.** These rows are descriptive only.

| Label | Quantity | PanDerm-L | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | I = interaction of M0 | 0.509 [0.460, 0.559] | 0.561 [0.508, 0.616] | 0.564 [0.514, 0.616] |
| * | I of N0 | 0.376 [0.335, 0.414] | 0.426 [0.383, 0.469] | 0.331 [0.290, 0.369] |
| * | I(M0) - I(N0) | 0.133 [0.091, 0.177] | 0.135 [0.095, 0.177] | 0.233 [0.187, 0.284] |
| * | loss of M0, trained with hair inside | 0.307 [0.268, 0.345] | 0.311 [0.270, 0.352] | 0.313 [0.271, 0.356] |
| * | loss of M0, trained with hair outside | -0.202 [-0.236, -0.169] | -0.250 [-0.287, -0.214] | -0.251 [-0.284, -0.218] |
| * | loss of N0, trained with hair inside | 0.156 [0.116, 0.194] | 0.220 [0.179, 0.258] | 0.156 [0.113, 0.196] |
| * | loss of N0, trained with hair outside | -0.220 [-0.255, -0.184] | -0.206 [-0.242, -0.170] | -0.175 [-0.210, -0.140] |
| * | M0 - N0, hair inside | 0.008 [-0.013, 0.028] | -0.013 [-0.031, 0.005] | 0.016 [-0.006, 0.038] |
| * | M0 - N0, hair outside | 0.154 [0.125, 0.186] | 0.098 [0.064, 0.132] | 0.199 [0.168, 0.230] |
| * | (M0 - N0) with hair outside minus (M0 - N0) with hair inside | 0.147 [0.113, 0.182] | 0.111 [0.074, 0.149] | 0.183 [0.147, 0.220] |
| * | M0, trained inside, rev_inside | 0.486 [0.442, 0.527] | 0.488 [0.443, 0.529] | 0.458 [0.412, 0.500] |
| * | M0, trained inside, rev_outside | 0.793 [0.756, 0.827] | 0.799 [0.761, 0.833] | 0.771 [0.729, 0.809] |
| * | M0, trained inside, corr_inside | 0.942 [0.929, 0.953] | 0.939 [0.926, 0.951] | 0.944 [0.931, 0.955] |
| * | M0, trained inside, corr_outside | 0.681 [0.637, 0.721] | 0.627 [0.582, 0.669] | 0.680 [0.637, 0.721] |
| * | M0, trained outside, rev_inside | 0.743 [0.708, 0.778] | 0.799 [0.766, 0.830] | 0.774 [0.740, 0.806] |
| * | M0, trained outside, rev_outside | 0.541 [0.498, 0.582] | 0.549 [0.504, 0.591] | 0.523 [0.479, 0.565] |
| * | M0, trained outside, corr_inside | 0.720 [0.693, 0.747] | 0.715 [0.687, 0.740] | 0.744 [0.719, 0.768] |
| * | M0, trained outside, corr_outside | 0.892 [0.868, 0.915] | 0.884 [0.858, 0.907] | 0.889 [0.863, 0.913] |
| * | N0, trained inside, rev_inside | 0.479 [0.434, 0.520] | 0.501 [0.456, 0.543] | 0.442 [0.398, 0.483] |
| * | N0, trained inside, rev_outside | 0.634 [0.584, 0.681] | 0.721 [0.673, 0.764] | 0.598 [0.548, 0.643] |
| * | N0, trained inside, corr_inside | 0.946 [0.932, 0.958] | 0.952 [0.941, 0.962] | 0.944 [0.930, 0.956] |
| * | N0, trained inside, corr_outside | 0.819 [0.785, 0.849] | 0.773 [0.732, 0.812] | 0.783 [0.742, 0.821] |
| * | N0, trained outside, rev_inside | 0.606 [0.564, 0.647] | 0.657 [0.617, 0.695] | 0.498 [0.459, 0.538] |
| * | N0, trained outside, rev_outside | 0.386 [0.348, 0.424] | 0.451 [0.408, 0.491] | 0.324 [0.287, 0.360] |
| * | N0, trained outside, corr_inside | 0.861 [0.840, 0.882] | 0.884 [0.865, 0.900] | 0.872 [0.853, 0.891] |
| * | N0, trained outside, corr_outside | 0.938 [0.920, 0.953] | 0.947 [0.931, 0.960] | 0.940 [0.923, 0.955] |

### Part 4: largest absolute standardised difference between images with and without hair, over the five folds (before → after weighting; limit 0.15)

| Label | Set | Class | Source | Lesion area | Age | Sex | Body site |
|---|---|---|---|---|---|---|---|
| * | training, hair inside | other | 0.05 → 0.00 | 0.02 → 0.00 | 0.40 → 0.19 | 0.26 → 0.17 | 0.59 → 0.00 |
| * | training, hair inside | melanoma | 0.26 → 0.23 | 0.16 → 0.48 | 1.00 → 0.90 | 0.77 → 0.33 | 0.94 → 0.85 |
| * | reversed test, hair inside | other | 0.05 → 0.04 | 0.10 → 0.09 | 0.59 → 0.16 | 0.25 → 0.15 | 0.64 → 0.00 |
| * | reversed test, hair inside | melanoma | 0.38 → 0.44 | 0.31 → 0.49 | 1.13 → 1.38 | 0.93 → 0.60 | 0.98 → 0.89 |
| * | training, hair outside | other | 0.06 → 0.00 | 0.03 → 0.00 | 0.27 → 0.06 | 0.40 → 0.13 | 0.40 → 0.00 |
| * | training, hair outside | melanoma | 0.31 → 0.28 | 0.23 → 0.35 | 0.43 → 0.35 | 0.67 → 0.14 | 0.78 → 0.30 |
| * | reversed test, hair outside | other | 0.09 → 0.06 | 0.15 → 0.14 | 0.49 → 0.19 | 0.53 → 0.16 | 0.56 → 0.23 |
| * | reversed test, hair outside | melanoma | 0.42 → 0.85 | 0.39 → 0.48 | 0.53 → 0.48 | 1.23 → 0.40 | 1.04 → 0.94 |
