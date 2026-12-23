# A79 — The location effect with naturally occurring hair (HAIRLOC-20261223-v1)

Every row is "*". Protocol: `PROTOCOL.md`; log: `STATUS.md`. Frozen at `b3bac57`, scored once (marker 2026-12-23 10:53:13 UTC). The direction was expected from earlier results of this project.

- **H1: "The location effect also appeared with naturally occurring hair."** Interaction I of the masked classifier M0 = **0.507**, 97.5 % interval [0.450, 0.563]; above 0 in each of the five folds (0.290 to 0.620).
- **H2: "Erasure improved the masked classifier when hair lay inside the lesion."** M1 − M0 = **0.131**, 97.5 % interval [0.114, 0.149] (0.620 against 0.489). No over-correction: M1's reversed AUROC is 0.305 *below* its correlated AUROC.
- **Part B (ISIC 2018): "erasure alone matched the full model".** T4 − N1 = 0.003 [−0.006, 0.012] (95 %), inside ±0.02. N1 − N0 = 0.230 [0.199, 0.264].

## What must be read with H1
- **Only 0.310 of the 0.507 is the loss of the classifier trained with hair inside the lesion.** The other 0.197 comes from the classifier trained with hair *outside*, which also fails at its own position: 0.549 on the reversed test with hair outside, 0.746 with hair inside, against 0.893 on the correlated test. The mask hides nearly all of that hair, so visible hair is unlikely to explain this part.
  With the drawn disc of A74 this second part was 0.000 in HIBA and 0.047 in MSKCC. Natural hair therefore differs from the disc: images with hair seem to differ from images without hair in more than the hair.
- A likely reason, not tested here: the design balances source and lesion size, not site, age or sex. In the training images of the main design the hair-free images show the lower extremity in about 36 % of the non-melanomas, the images with hair in 15 % (inside) and 23 % (outside); patients in the images with hair are more often male. A few hairs of the "outside" group also lie inside the lesion (less than 10 % by definition).
- **The interaction is not specific to masking.** It is 0.368 [0.327, 0.405] for the whole-image classifier N0 and 0.392 [0.353, 0.431] for T4. M0's is the largest.

## Does masking help or harm?
- **Hair outside: it helped.** M0 − N0 = 0.177 [0.148, 0.208], but only from 0.371 to 0.549, still far below M0's correlated 0.893.
- **Hair inside: it neither helped nor harmed.** M0 − N0 = −0.008 [−0.026, 0.011]; both are near chance (0.489 and 0.497).
- The difference between the two (crossover) is 0.185 [0.153, 0.218]. In the design balanced for source only it is 0.149 [0.119, 0.179], close to the +0.147 found earlier with DINOv2.

## Erasure and T4 with hair inside
- On the reversed test with hair inside: N1 0.648, T4 0.644, M1 0.620, N0 0.497, M0 0.489. Erasure on the whole image (N1) and T4 beat masking alone by 0.159 [0.137, 0.181] and 0.155 [0.131, 0.179].
- **T4 adds nothing to erasure alone here either:** T4 − N1 = −0.004 [−0.016, 0.008] with hair inside, −0.020 [−0.036, −0.004] with hair outside (N1 better).
- **No method is robust.** The best reversed AUROC with hair inside is 0.648, against 0.926 to 0.954 on the correlated test.
- **With hair outside, masking is better than T4:** T4 − M0 = −0.062 [−0.097, −0.030]; T4 is at 0.486.

## Other checks (descriptive)
- Second design (source only): I of M0 = 0.430 [0.387, 0.468] and M1 − M0 = 0.171 [0.149, 0.194] (97.5 %). Both designs show the effect.
- Without images that have a dark corner: I = 0.371 [0.273, 0.481] and M1 − M0 = 0.125 [0.107, 0.143] (97.5 %). This variant is small: the reversed set with hair outside has 113 melanomas in all and 10 in the smallest fold; one correlated set has 3, so those rows have as few as 9,485 valid draws. In one fold too few melanomas without hair were left to erase the hair label.

## Always stated with these results
- Hair is natural and unaltered, but the sets are selected so that hair and diagnosis are strongly linked. This is a stress test, not clinical prevalence.
- Hair can stand for site, age and sex. Source and lesion size are balanced; those three are not. Earlier work here found that removing the hair pixels closed less than half of the gap.
- The hair channel includes rulers. Its masks come from a published archive and were not checked by a clinician.
- The direction was expected from earlier results of this project.
- PanDerm's preprocessing keeps the central part of each picture. Hair near the edge can be invisible to every classifier, while the hair amounts refer to the whole picture.
- Folds separate lesion groups. 1,631 of the 12,928 images have no lesion ID; for them separation cannot be guaranteed beyond byte-identical files.

## Deviations and technical notes
- No deviation from the protocol. The details it leaves open were fixed in `STATUS.md` before the first fit of the main design: folds stratified by label, how the larger training set is cut, the validation sets of the second design, and the dark-corner variant being rebuilt and refitted.
- Hair groups equal the registered counts. 6 images with an empty lesion mask are excluded. The support rule was met in all folds without merging size bins.
- One of our own feature checks was too strict and was corrected before any fit of the main design (43 images whose masked border lies outside the encoder's crop); no feature changed.
- 1,100 fits, no failed candidate. All 18 tests pass on the frozen code. Statistics recomputed from the saved predictions are identical, and so are the rebuilt tables.

### Primary contrasts

| Label | Contrast | Estimate [97.5 % interval] | Valid draws | Result |
|---|---|---|---|---|
| * | **H1: interaction I of M0** | 0.507 [0.450, 0.563] | 10,000 | The location effect also appeared with naturally occurring hair |
| * | **H2: M1 - M0, hair inside in training and test** | 0.131 [0.114, 0.149] | 10,000 | Erasure improved the masked classifier when hair lay inside the lesion |

Over-correction check: M1 with hair inside, reversed minus correlated AUROC = -0.305 [-0.341, -0.270] (95 %): not over-corrected (limit 0.02).

## Main design (balanced for source and lesion size)

### AUROC, mean of five folds [95 % interval]

| Label | Classifier | Trained with hair | Reversed test, hair outside | Reversed test, hair inside | Loss (outside − inside) | Correlated, hair outside | Correlated, hair inside | Clean |
|---|---|---|---|---|---|---|---|---|
| * | N0 whole | inside | 0.642 [0.591, 0.691] | 0.497 [0.453, 0.539] | 0.145 [0.107, 0.182] | 0.811 [0.776, 0.841] | 0.954 [0.943, 0.963] | 0.723 [0.698, 0.748] |
| * | N0 whole | outside | 0.371 [0.335, 0.409] | 0.594 [0.554, 0.633] | -0.222 [-0.254, -0.189] | 0.933 [0.915, 0.948] | 0.865 [0.844, 0.884] | 0.631 [0.607, 0.656] |
| * | N1 whole + erasure | inside | 0.766 [0.725, 0.803] | 0.648 [0.612, 0.683] | 0.117 [0.085, 0.149] | 0.744 [0.704, 0.781] | 0.931 [0.917, 0.943] | 0.756 [0.734, 0.779] |
| * | N1 whole + erasure | outside | 0.506 [0.466, 0.547] | 0.751 [0.717, 0.783] | -0.245 [-0.277, -0.212] | 0.911 [0.886, 0.932] | 0.778 [0.752, 0.802] | 0.663 [0.638, 0.687] |
| * | M0 masked | inside | 0.799 [0.761, 0.833] | 0.489 [0.447, 0.530] | 0.310 [0.272, 0.347] | 0.668 [0.624, 0.707] | 0.946 [0.935, 0.956] | 0.736 [0.712, 0.760] |
| * | M0 masked | outside | 0.549 [0.508, 0.591] | 0.746 [0.712, 0.779] | -0.197 [-0.229, -0.164] | 0.893 [0.870, 0.914] | 0.716 [0.688, 0.742] | 0.624 [0.597, 0.649] |
| * | M1 masked + erasure | inside | 0.823 [0.791, 0.854] | 0.620 [0.582, 0.657] | 0.203 [0.172, 0.234] | 0.693 [0.652, 0.731] | 0.926 [0.912, 0.938] | 0.755 [0.731, 0.778] |
| * | M1 masked + erasure | outside | 0.555 [0.514, 0.597] | 0.785 [0.754, 0.816] | -0.231 [-0.262, -0.198] | 0.891 [0.867, 0.913] | 0.685 [0.656, 0.712] | 0.623 [0.597, 0.649] |
| * | T4 | inside | 0.770 [0.729, 0.806] | 0.644 [0.607, 0.679] | 0.126 [0.094, 0.156] | 0.736 [0.695, 0.775] | 0.940 [0.928, 0.950] | 0.760 [0.737, 0.782] |
| * | T4 | outside | 0.486 [0.447, 0.526] | 0.753 [0.721, 0.784] | -0.267 [-0.297, -0.235] | 0.918 [0.895, 0.937] | 0.781 [0.757, 0.804] | 0.647 [0.624, 0.671] |

### Interaction I = loss(trained inside) − loss(trained outside) [95 % interval]

| Label | N0 whole | N1 whole + erasure | M0 masked | M1 masked + erasure | T4 |
|---|---|---|---|---|---|
| * | 0.368 [0.327, 0.405] | 0.363 [0.323, 0.401] | 0.507 [0.458, 0.556] | 0.433 [0.390, 0.477] | 0.392 [0.353, 0.431] |

### Differences on the reversed test, hair at the same position in training and test [95 % interval]

| Label | Contrast | Hair outside | Hair inside |
|---|---|---|---|
| * | M0 − N0 | 0.177 [0.148, 0.208] | -0.008 [-0.026, 0.011] |
| * | M1 − M0 | 0.006 [-0.001, 0.013] | 0.131 [0.116, 0.147] |
| * | N1 − N0 | 0.135 [0.115, 0.154] | 0.151 [0.136, 0.168] |
| * | M1 − N1 | 0.049 [0.016, 0.082] | -0.028 [-0.049, -0.008] |
| * | N1 − M0 | -0.043 [-0.078, -0.010] | 0.159 [0.137, 0.181] |
| * | T4 − M0 | -0.062 [-0.097, -0.030] | 0.155 [0.131, 0.179] |
| * | T4 − N1 | -0.020 [-0.036, -0.004] | -0.004 [-0.016, 0.008] |
| * | T4 − N0 | 0.115 [0.094, 0.136] | 0.147 [0.129, 0.167] |
| * | T4 − M1 | -0.068 [-0.102, -0.036] | 0.024 [0.001, 0.047] |

Crossover, (M0 − N0) with hair outside minus (M0 − N0) with hair inside: 0.185 [0.153, 0.218].

### Per fold [95 % interval]

| Label | Quantity | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|
| * | I of M0 | 0.620 [0.524, 0.706] | 0.488 [0.383, 0.598] | 0.549 [0.411, 0.670] | 0.587 [0.479, 0.690] | 0.290 [0.182, 0.408] |
| * | H2: M1 - M0, hair inside | 0.157 [0.120, 0.195] | 0.114 [0.080, 0.150] | 0.145 [0.109, 0.182] | 0.118 [0.091, 0.143] | 0.121 [0.095, 0.152] |

## Second design (balanced for source only)

I of M0 = 0.430 [0.387, 0.468]; M1 − M0 with hair inside = 0.171 [0.149, 0.194] (97.5 %, descriptive); M1 reversed minus correlated = -0.174 [-0.213, -0.136].

### AUROC, mean of five folds [95 % interval]

| Label | Classifier | Trained with hair | Reversed test, hair outside | Reversed test, hair inside | Loss (outside − inside) | Correlated, hair outside | Correlated, hair inside | Clean |
|---|---|---|---|---|---|---|---|---|
| * | N0 whole | inside | 0.660 [0.617, 0.702] | 0.545 [0.502, 0.588] | 0.115 [0.091, 0.138] | 0.871 [0.848, 0.891] | 0.935 [0.915, 0.953] | 0.735 [0.711, 0.759] |
| * | N0 whole | outside | 0.455 [0.416, 0.495] | 0.602 [0.561, 0.645] | -0.147 [-0.171, -0.121] | 0.931 [0.914, 0.946] | 0.921 [0.900, 0.939] | 0.672 [0.647, 0.697] |
| * | N1 whole + erasure | inside | 0.730 [0.695, 0.765] | 0.734 [0.702, 0.765] | -0.004 [-0.025, 0.016] | 0.846 [0.817, 0.873] | 0.895 [0.865, 0.922] | 0.755 [0.732, 0.776] |
| * | N1 whole + erasure | outside | 0.648 [0.612, 0.683] | 0.760 [0.727, 0.792] | -0.113 [-0.133, -0.091] | 0.881 [0.854, 0.905] | 0.843 [0.813, 0.871] | 0.726 [0.702, 0.749] |
| * | M0 masked | inside | 0.807 [0.774, 0.838] | 0.546 [0.505, 0.589] | 0.261 [0.232, 0.288] | 0.730 [0.693, 0.765] | 0.924 [0.901, 0.945] | 0.742 [0.718, 0.765] |
| * | M0 masked | outside | 0.605 [0.565, 0.646] | 0.774 [0.741, 0.806] | -0.168 [-0.191, -0.146] | 0.880 [0.855, 0.903] | 0.793 [0.762, 0.824] | 0.689 [0.664, 0.714] |
| * | M1 masked + erasure | inside | 0.783 [0.747, 0.817] | 0.717 [0.687, 0.748] | 0.066 [0.042, 0.087] | 0.765 [0.730, 0.798] | 0.892 [0.862, 0.919] | 0.738 [0.713, 0.762] |
| * | M1 masked + erasure | outside | 0.670 [0.635, 0.707] | 0.804 [0.774, 0.833] | -0.134 [-0.154, -0.112] | 0.861 [0.833, 0.888] | 0.759 [0.725, 0.793] | 0.703 [0.678, 0.728] |
| * | T4 | inside | 0.744 [0.708, 0.778] | 0.730 [0.698, 0.761] | 0.014 [-0.007, 0.034] | 0.842 [0.812, 0.870] | 0.913 [0.887, 0.937] | 0.750 [0.727, 0.772] |
| * | T4 | outside | 0.642 [0.606, 0.678] | 0.764 [0.731, 0.796] | -0.122 [-0.144, -0.100] | 0.889 [0.863, 0.912] | 0.848 [0.820, 0.875] | 0.721 [0.697, 0.744] |

### Interaction I = loss(trained inside) − loss(trained outside) [95 % interval]

| Label | N0 whole | N1 whole + erasure | M0 masked | M1 masked + erasure | T4 |
|---|---|---|---|---|---|
| * | 0.262 [0.238, 0.284] | 0.109 [0.087, 0.129] | 0.430 [0.393, 0.463] | 0.200 [0.172, 0.225] | 0.136 [0.113, 0.158] |

### Differences on the reversed test, hair at the same position in training and test [95 % interval]

| Label | Contrast | Hair outside | Hair inside |
|---|---|---|---|
| * | M0 − N0 | 0.150 [0.121, 0.180] | 0.001 [-0.021, 0.023] |
| * | M1 − M0 | 0.065 [0.052, 0.078] | 0.171 [0.152, 0.191] |
| * | N1 − N0 | 0.192 [0.173, 0.210] | 0.189 [0.169, 0.210] |
| * | M1 − N1 | 0.023 [-0.006, 0.055] | -0.017 [-0.038, 0.005] |
| * | N1 − M0 | 0.042 [0.008, 0.073] | 0.188 [0.161, 0.215] |
| * | T4 − M0 | 0.037 [0.001, 0.070] | 0.183 [0.159, 0.208] |
| * | T4 − N1 | -0.005 [-0.018, 0.006] | -0.004 [-0.017, 0.009] |
| * | T4 − N0 | 0.187 [0.164, 0.208] | 0.185 [0.165, 0.206] |
| * | T4 − M1 | -0.028 [-0.063, 0.002] | 0.012 [-0.009, 0.033] |

Crossover, (M0 − N0) with hair outside minus (M0 − N0) with hair inside: 0.149 [0.119, 0.179].

### Per fold [95 % interval]

| Label | Quantity | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|
| * | I of M0 | 0.464 [0.381, 0.536] | 0.370 [0.294, 0.446] | 0.432 [0.349, 0.505] | 0.472 [0.379, 0.556] | 0.409 [0.335, 0.483] |
| * | H2: M1 - M0, hair inside | 0.179 [0.134, 0.226] | 0.202 [0.156, 0.255] | 0.153 [0.113, 0.193] | 0.178 [0.142, 0.217] | 0.144 [0.100, 0.194] |

## Main design, rebuilt without images that have a dark corner

I of M0 = 0.371 [0.273, 0.481]; M1 − M0 with hair inside = 0.125 [0.107, 0.143] (97.5 %, descriptive); M1 reversed minus correlated = -0.333 [-0.382, -0.287].

### AUROC, mean of five folds [95 % interval]

| Label | Classifier | Trained with hair | Reversed test, hair outside | Reversed test, hair inside | Loss (outside − inside) | Correlated, hair outside | Correlated, hair inside | Clean |
|---|---|---|---|---|---|---|---|---|
| * | N0 whole | inside | 0.529 [0.459, 0.605] | 0.448 [0.392, 0.502] | 0.081 [0.012, 0.159] | 0.785 [0.726, 0.835] | 0.944 [0.930, 0.955] | 0.676 [0.648, 0.703] |
| * | N0 whole | outside | 0.370 [0.313, 0.439] | 0.477 [0.432, 0.527] | -0.108 [-0.171, -0.035] | 0.878 [0.792, 0.937] | 0.832 [0.806, 0.855] | 0.564 [0.536, 0.593] |
| * | N1 whole + erasure | inside | 0.670 [0.606, 0.738] | 0.606 [0.554, 0.654] | 0.065 [0.002, 0.134] | 0.726 [0.665, 0.786] | 0.922 [0.905, 0.937] | 0.711 [0.685, 0.736] |
| * | N1 whole + erasure | outside | 0.467 [0.413, 0.531] | 0.620 [0.575, 0.667] | -0.153 [-0.210, -0.088] | 0.845 [0.742, 0.916] | 0.765 [0.735, 0.793] | 0.598 [0.571, 0.627] |
| * | M0 masked | inside | 0.732 [0.664, 0.801] | 0.465 [0.409, 0.519] | 0.267 [0.194, 0.347] | 0.599 [0.535, 0.662] | 0.937 [0.922, 0.949] | 0.687 [0.659, 0.714] |
| * | M0 masked | outside | 0.645 [0.586, 0.702] | 0.749 [0.706, 0.791] | -0.104 [-0.166, -0.045] | 0.779 [0.677, 0.866] | 0.654 [0.622, 0.685] | 0.563 [0.535, 0.591] |
| * | M1 masked + erasure | inside | 0.784 [0.725, 0.844] | 0.590 [0.538, 0.638] | 0.195 [0.131, 0.263] | 0.625 [0.560, 0.689] | 0.923 [0.905, 0.937] | 0.703 [0.675, 0.728] |
| * | M1 masked + erasure | outside | 0.644 [0.588, 0.700] | 0.771 [0.732, 0.811] | -0.127 [-0.184, -0.070] | 0.774 [0.671, 0.863] | 0.633 [0.602, 0.664] | 0.562 [0.533, 0.590] |
| * | T4 | inside | 0.673 [0.612, 0.740] | 0.598 [0.545, 0.646] | 0.076 [0.014, 0.144] | 0.763 [0.705, 0.816] | 0.924 [0.907, 0.938] | 0.695 [0.669, 0.721] |
| * | T4 | outside | 0.496 [0.439, 0.565] | 0.667 [0.623, 0.712] | -0.171 [-0.229, -0.102] | 0.837 [0.739, 0.911] | 0.750 [0.720, 0.780] | 0.604 [0.577, 0.631] |

### Interaction I = loss(trained inside) − loss(trained outside) [95 % interval]

| Label | N0 whole | N1 whole + erasure | M0 masked | M1 masked + erasure | T4 |
|---|---|---|---|---|---|
| * | 0.189 [0.106, 0.278] | 0.218 [0.138, 0.302] | 0.371 [0.285, 0.468] | 0.321 [0.244, 0.407] | 0.246 [0.165, 0.329] |

### Differences on the reversed test, hair at the same position in training and test [95 % interval]

| Label | Contrast | Hair outside | Hair inside |
|---|---|---|---|
| * | M0 − N0 | 0.275 [0.209, 0.334] | 0.017 [-0.003, 0.038] |
| * | M1 − M0 | -0.000 [-0.009, 0.010] | 0.125 [0.109, 0.141] |
| * | N1 − N0 | 0.097 [0.067, 0.126] | 0.158 [0.139, 0.178] |
| * | M1 − N1 | 0.178 [0.113, 0.234] | -0.016 [-0.038, 0.006] |
| * | N1 − M0 | -0.178 [-0.234, -0.113] | 0.140 [0.113, 0.168] |
| * | T4 − M0 | -0.148 [-0.208, -0.079] | 0.132 [0.106, 0.159] |
| * | T4 − N1 | 0.030 [0.001, 0.058] | -0.008 [-0.019, 0.003] |
| * | T4 − N0 | 0.126 [0.092, 0.163] | 0.150 [0.131, 0.170] |
| * | T4 − M1 | -0.148 [-0.208, -0.079] | 0.008 [-0.014, 0.030] |

Crossover, (M0 − N0) with hair outside minus (M0 − N0) with hair inside: 0.257 [0.188, 0.320].

### Per fold [95 % interval]

| Label | Quantity | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|
| * | I of M0 | 0.330 [0.024, 0.643] | 0.649 [0.524, 0.791] | 0.497 [0.291, 0.693] | 0.319 [0.181, 0.452] | 0.060 [-0.136, 0.261] |
| * | H2: M1 - M0, hair inside | 0.134 [0.106, 0.165] | 0.110 [0.087, 0.136] | 0.126 [0.091, 0.162] | 0.130 [0.090, 0.170] | 0.123 [0.079, 0.173] |

## Part B: ISIC 2018 trap sets, PanDerm-L [95 % interval]

| Label | Classifier | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | Mean |
|---|---|---|---|---|---|---|---|
| * | N0 | 0.442 [0.385, 0.497] | 0.470 [0.415, 0.525] | 0.437 [0.378, 0.495] | 0.479 [0.421, 0.536] | 0.450 [0.396, 0.505] | 0.455 [0.406, 0.505] |
| * | N1 (erasure, unmodified images only) | 0.682 [0.633, 0.729] | 0.692 [0.642, 0.740] | 0.672 [0.622, 0.720] | 0.702 [0.656, 0.747] | 0.681 [0.634, 0.727] | 0.686 [0.642, 0.728] |
| * | T4 (saved refit of A75) | 0.685 [0.634, 0.734] | 0.689 [0.638, 0.737] | 0.674 [0.624, 0.724] | 0.708 [0.663, 0.752] | 0.688 [0.641, 0.734] | 0.689 [0.645, 0.731] |

T4 − N1 = 0.003 [-0.006, 0.012]: erasure alone matched the full model. N1 − N0 = 0.230 [0.199, 0.264].

## Images per set (all folds)

| Label | Design | Set | Images | Melanomas (with hair) | Others (with hair) | Smallest fold: melanomas |
|---|---|---|---|---|---|---|
| * | main | clean | 4,366 | 817 (0) | 3,549 (0) | 146 |
| * | main | corr_inside | 3,529 | 1,631 (1,470) | 1,898 (189) | 313 |
| * | main | corr_outside | 2,136 | 262 (234) | 1,874 (185) | 43 |
| * | main | rev_inside | 5,239 | 446 (45) | 4,793 (4,312) | 76 |
| * | main | rev_outside | 2,776 | 332 (34) | 2,444 (2,199) | 54 |
| * | main | train_inside | 6,610 | 905 (815) | 5,705 (570) | 173 |
| * | main | train_outside | 6,610 | 905 (818) | 5,705 (570) | 173 |
| * | main | val_inside | 3,529 | 1,631 (1,470) | 1,898 (189) | 313 |
| * | main | val_outside | 2,136 | 262 (234) | 1,874 (185) | 43 |
| * | nocorner | clean | 3,467 | 607 (0) | 2,860 (0) | 108 |
| * | nocorner | corr_inside | 1,955 | 815 (734) | 1,140 (113) | 148 |
| * | nocorner | corr_outside | 1,094 | 73 (67) | 1,021 (95) | 3 |
| * | nocorner | rev_inside | 3,294 | 221 (16) | 3,073 (2,764) | 35 |
| * | nocorner | rev_outside | 1,359 | 113 (7) | 1,246 (1,120) | 10 |
| * | nocorner | train_inside | 3,457 | 261 (235) | 3,196 (320) | 39 |
| * | nocorner | train_outside | 3,457 | 261 (243) | 3,196 (319) | 39 |
| * | nocorner | val_inside | 1,955 | 815 (734) | 1,140 (113) | 148 |
| * | nocorner | val_outside | 1,094 | 73 (67) | 1,021 (95) | 3 |
| * | source | clean | 4,366 | 817 (0) | 3,549 (0) | 146 |
| * | source | corr_inside | 2,316 | 294 (266) | 2,022 (203) | 50 |
| * | source | corr_outside | 2,316 | 294 (266) | 2,022 (203) | 50 |
| * | source | rev_inside | 2,901 | 450 (44) | 2,451 (2,205) | 75 |
| * | source | rev_outside | 2,901 | 450 (44) | 2,451 (2,205) | 75 |
| * | source | train_inside | 7,079 | 939 (844) | 6,140 (616) | 179 |
| * | source | train_outside | 7,079 | 939 (844) | 6,140 (616) | 179 |
| * | source | val_inside | 2,316 | 294 (266) | 2,022 (203) | 50 |
| * | source | val_outside | 2,316 | 294 (266) | 2,022 (203) | 50 |

Sums over folds; an image can be in the training sets of up to three folds.

## Lesion area: standardised difference, hair minus free images (mean of folds)

| Label | Design | Hair | Class | Before | Training | Validation | Reversed test | Correlated test |
|---|---|---|---|---|---|---|---|---|
| * | main | inside | melanoma | 0.92 | -0.03 | -0.03 | -0.03 | 0.02 |
| * | main | inside | other | 1.32 | 0.07 | 0.05 | 0.06 | 0.03 |
| * | main | outside | melanoma | -1.09 | 0.03 | -0.04 | -0.04 | -0.02 |
| * | main | outside | other | -0.74 | -0.08 | -0.08 | -0.04 | -0.06 |
| * | source | inside | melanoma | 0.92 | 0.59 | 0.43 | 0.78 | 0.43 |
| * | source | inside | other | 1.32 | 1.01 | 1.11 | 1.06 | 1.11 |
| * | source | outside | melanoma | -1.09 | -1.30 | -1.92 | -1.51 | -1.92 |
| * | source | outside | other | -0.74 | -1.10 | -1.07 | -1.10 | -1.07 |
| * | nocorner | inside | melanoma | 1.15 | -0.09 | 0.05 | 0.14 | 0.02 |
| * | nocorner | inside | other | 1.44 | 0.04 | 0.10 | 0.05 | 0.10 |
| * | nocorner | outside | melanoma | -0.90 | 0.43 | 0.09 | -0.25 | 0.12 |
| * | nocorner | outside | other | -0.63 | -0.09 | -0.10 | -0.10 | -0.04 |

## Images left out of T4 (no valid disc place), sum over folds

| Label | Design | Set | Left out | Melanomas among them | Of |
|---|---|---|---|---|---|
| * | main | train_inside | 87 | 34 | 6,610 |
| * | main | train_outside | 148 | 43 | 6,610 |
| * | main | val_inside | 74 | 62 | 3,529 |
| * | main | val_outside | 45 | 10 | 2,136 |
| * | nocorner | train_inside | 37 | 20 | 3,457 |
| * | nocorner | train_outside | 47 | 9 | 3,457 |
| * | nocorner | val_inside | 60 | 54 | 1,955 |
| * | nocorner | val_outside | 14 | 1 | 1,094 |
| * | source | train_inside | 133 | 30 | 7,079 |
| * | source | train_outside | 208 | 53 | 7,079 |
| * | source | val_inside | 42 | 5 | 2,316 |
| * | source | val_outside | 64 | 17 | 2,316 |

## Chosen settings (validation data only): C (λ for T4), validation AUROC

| Label | Set | N0 | N1 | M0 | M1 | T4 |
|---|---|---|---|---|---|---|
| * | main_0_inside | C 0.3; 0.960 | C 1.0; 0.930 | C 0.3; 0.946 | C 3.0; 0.922 | C 30.0, λ 1.0; 0.937 |
| * | main_0_outside | C 0.3; 0.922 | C 1.0; 0.866 | C 0.3; 0.869 | C 0.3; 0.862 | C 10.0, λ 1.0; 0.883 |
| * | main_1_inside | C 0.3; 0.965 | C 1.0; 0.948 | C 1.0; 0.956 | C 1.0; 0.941 | C 10.0, λ 1.0; 0.944 |
| * | main_1_outside | C 1.0; 0.927 | C 30.0; 0.889 | C 3.0; 0.873 | C 3.0; 0.870 | C 30.0, λ 1.0; 0.894 |
| * | main_2_inside | C 1.0; 0.951 | C 3.0; 0.930 | C 1.0; 0.949 | C 3.0; 0.931 | C 30.0, λ 1.0; 0.937 |
| * | main_2_outside | C 0.3; 0.924 | C 30.0; 0.903 | C 3.0; 0.891 | C 3.0; 0.886 | C 30.0, λ 1.0; 0.920 |
| * | main_3_inside | C 1.0; 0.969 | C 3.0; 0.958 | C 1.0; 0.959 | C 3.0; 0.946 | C 30.0, λ 0.1; 0.957 |
| * | main_3_outside | C 1.0; 0.955 | C 3.0; 0.933 | C 3.0; 0.925 | C 1.0; 0.927 | C 30.0, λ 1.0; 0.938 |
| * | main_4_inside | C 3.0; 0.942 | C 10.0; 0.928 | C 1.0; 0.934 | C 3.0; 0.914 | C 30.0, λ 1.0; 0.943 |
| * | main_4_outside | C 1.0; 0.920 | C 10.0; 0.907 | C 1.0; 0.897 | C 1.0; 0.897 | C 10.0, λ 1.0; 0.908 |
| * | source_0_inside | C 0.3; 0.977 | C 1.0; 0.929 | C 3.0; 0.973 | C 10.0; 0.952 | C 30.0, λ 1.0; 0.942 |
| * | source_0_outside | C 0.3; 0.939 | C 0.3; 0.871 | C 0.3; 0.868 | C 0.3; 0.855 | C 1.0, λ 1.0; 0.879 |
| * | source_1_inside | C 1.0; 0.933 | C 3.0; 0.911 | C 0.3; 0.930 | C 0.3; 0.901 | C 3.0, λ 1.0; 0.909 |
| * | source_1_outside | C 0.3; 0.927 | C 3.0; 0.880 | C 3.0; 0.851 | C 3.0; 0.840 | C 30.0, λ 0.1; 0.892 |
| * | source_2_inside | C 3.0; 0.920 | C 30.0; 0.897 | C 1.0; 0.925 | C 3.0; 0.896 | C 30.0, λ 0.1; 0.892 |
| * | source_2_outside | C 1.0; 0.933 | C 3.0; 0.911 | C 3.0; 0.896 | C 3.0; 0.883 | C 3.0, λ 1.0; 0.889 |
| * | source_3_inside | C 0.3; 0.954 | C 1.0; 0.944 | C 1.0; 0.950 | C 3.0; 0.938 | C 30.0, λ 1.0; 0.949 |
| * | source_3_outside | C 1.0; 0.923 | C 3.0; 0.868 | C 1.0; 0.911 | C 1.0; 0.903 | C 10.0, λ 0.01; 0.890 |
| * | source_4_inside | C 1.0; 0.944 | C 30.0; 0.891 | C 1.0; 0.882 | C 30.0; 0.828 | C 30.0, λ 1.0; 0.897 |
| * | source_4_outside | C 3.0; 0.941 | C 10.0; 0.911 | C 1.0; 0.888 | C 10.0; 0.865 | C 30.0, λ 0.1; 0.912 |
| * | nocorner_0_inside | C 1.0; 0.941 | C 1.0; 0.911 | C 3.0; 0.934 | C 3.0; 0.917 | C 1.0, λ 0.01; 0.899 |
| * | nocorner_0_outside | C 0.3; 0.895 | C 30.0; 0.844 | C 0.3; 0.783 | C 0.3; 0.774 | C 10.0, λ 0.01; 0.859 |
| * | nocorner_1_inside | C 1.0; 0.937 | C 1.0; 0.915 | C 1.0; 0.935 | C 1.0; 0.926 | C 10.0, λ 1.0; 0.924 |
| * | nocorner_1_outside | C 0.3; 0.814 | C 1.0; 0.697 | C 1.0; 0.740 | C 0.3; 0.729 | C 30.0, λ 1.0; 0.713 |
| * | nocorner_2_inside | C 1.0; 0.949 | C 3.0; 0.933 | C 3.0; 0.943 | C 3.0; 0.931 | C 3.0, λ 0.1; 0.927 |
| * | nocorner_2_outside | C 3.0; 0.878 | C 3.0; 0.878 | C 0.3; 0.750 | C 0.3; 0.750 | C 10.0, λ 0.1; 0.885 |
| * | nocorner_3_inside | C 1.0; 0.958 | C 1.0; 0.940 | C 1.0; 0.955 | C 3.0; 0.935 | C 3.0, λ 1.0; 0.939 |
| * | nocorner_3_outside | C 10.0; 0.945 | C 10.0; 0.932 | C 10.0; 0.943 | C 10.0; 0.940 | C 10.0, λ 0.01; 0.943 |
| * | nocorner_4_inside | C 0.3; 0.926 | C 1.0; 0.884 | C 0.3; 0.909 | C 1.0; 0.875 | C 30.0, λ 1.0; 0.894 |
| * | nocorner_4_outside | C 0.3; 0.798 | C 1.0; 0.833 | C 30.0; 0.708 | C 30.0; 0.693 | C 30.0, λ 1.0; 0.876 |
| * | cbd_split1 | C 30.0; 0.596 | C 0.3; 0.787 | – | – | – |
| * | cbd_split2 | C 30.0; 0.549 | C 0.3; 0.716 | – | – | – |
| * | cbd_split3 | C 30.0; 0.591 | C 0.3; 0.725 | – | – | – |
| * | cbd_split4 | C 3.0; 0.428 | C 0.3; 0.672 | – | – | – |
| * | cbd_split5 | C 30.0; 0.488 | C 0.3; 0.681 | – | – | – |
