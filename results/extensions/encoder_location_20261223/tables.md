### The four primary tests

| Label | Data set | Encoder | Input transform | Interaction I [98.75 % interval] | Valid draws | Folds above 0 | Informative | Result |
|---|---|---|---|---|---|---|---|---|
| * | HIBA | DermLIP PanDerm-B | whole image: resize 224 bicubic, no crop, CLIP mean and standard deviation (model repository) | 0.358 [0.305, 0.417] | 10,000 | 5 of 5 | yes | The location effect also appeared with DermLIP PanDerm-B in HIBA |
| * | HIBA | DINOv2-L | resize 256, centre crop 224, ImageNet mean and standard deviation | 0.437 [0.378, 0.501] | 10,000 | 5 of 5 | yes | The location effect also appeared with DINOv2-L in HIBA |
| * | ISIC 2019 (natural hair) | DermLIP PanDerm-B | centre crop: resize 256 bilinear, crop 224, ImageNet mean, nearly the same standard deviation (authors' probe code) | 0.548 [0.481, 0.613] | 10,000 | 5 of 5 | yes | The location effect also appeared with DermLIP PanDerm-B in ISIC 2019 (natural hair) |
| * | ISIC 2019 (natural hair) | DINOv2-L | resize 256, centre crop 224, ImageNet mean and standard deviation | 0.559 [0.494, 0.623] | 10,000 | 5 of 5 | yes | The location effect also appeared with DINOv2-L in ISIC 2019 (natural hair) |

PanDerm-L's I from the committed predictions, for comparison: HIBA 0.417 [0.360, 0.476]; ISIC 2019 (natural hair) 0.507 [0.443, 0.569] (98.75 %).

### PanDerm-L's interaction minus the encoder's (paired, 95 %)

| Label | Data set | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|
| * | HIBA | +0.060 [0.025, 0.094] | -0.020 [-0.049, 0.008] |
| * | ISIC 2019 (natural hair) | -0.041 [-0.070, -0.011] | -0.052 [-0.081, -0.025] |

DermLIP's two rows use different transforms, so its HIBA and hair interactions are not compared in size. In HIBA its difference from PanDerm-L also includes the different transform (PanDerm-L sees the centre crop).

*HIBA, tables below: DermLIP's input is the whole image: resize 224 bicubic, no crop, CLIP mean and standard deviation (model repository).*

### HIBA: AUROC, mean of five folds [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | A1-in, disc outside | 0.884 [0.843, 0.911] | 0.915 [0.883, 0.938] | 0.881 [0.842, 0.909] |
| * | A1-in, disc inside | 0.467 [0.399, 0.523] | 0.554 [0.489, 0.607] | 0.449 [0.380, 0.506] |
| * | A1-in, unmodified | 0.884 [0.843, 0.911] | 0.915 [0.883, 0.938] | 0.881 [0.842, 0.909] |
| * | A1-out, disc outside | 0.904 [0.868, 0.928] | 0.930 [0.902, 0.951] | 0.896 [0.860, 0.923] |
| * | A1-out, disc inside | 0.904 [0.868, 0.930] | 0.927 [0.897, 0.949] | 0.901 [0.866, 0.928] |
| * | A1-out, unmodified | 0.904 [0.868, 0.928] | 0.930 [0.902, 0.951] | 0.896 [0.860, 0.923] |

### HIBA: Loss (outside minus inside) [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | loss A1-in | 0.417 [0.374, 0.464] | 0.361 [0.320, 0.408] | 0.432 [0.388, 0.482] |
| * | loss A1-out | -0.000 [-0.005, 0.005] | 0.003 [-0.002, 0.009] | -0.005 [-0.012, 0.001] |

### HIBA: Balanced accuracy at 0.5 [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | A1-in, disc outside | 0.580 [0.551, 0.612] | 0.601 [0.566, 0.639] | 0.577 [0.542, 0.612] |
| * | A1-in, disc inside | 0.532 [0.493, 0.568] | 0.551 [0.510, 0.591] | 0.510 [0.465, 0.548] |
| * | A1-in, unmodified | 0.580 [0.551, 0.612] | 0.601 [0.566, 0.639] | 0.577 [0.542, 0.612] |
| * | A1-out, disc outside | 0.714 [0.669, 0.758] | 0.753 [0.708, 0.796] | 0.741 [0.696, 0.786] |
| * | A1-out, disc inside | 0.716 [0.671, 0.761] | 0.748 [0.703, 0.790] | 0.741 [0.696, 0.786] |
| * | A1-out, unmodified | 0.714 [0.669, 0.758] | 0.753 [0.708, 0.796] | 0.741 [0.696, 0.786] |

### HIBA: I in each test fold

| Label | Encoder | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|
| * | PanDerm-L (A74, A79) | 0.461 | 0.444 | 0.423 | 0.394 | 0.364 |
| * | DermLIP PanDerm-B | 0.459 | 0.370 | 0.314 | 0.316 | 0.330 |
| * | DINOv2-L | 0.492 | 0.461 | 0.428 | 0.376 | 0.427 |

*ISIC 2019 (natural hair), tables below: DermLIP's input is the centre crop: resize 256 bilinear, crop 224, ImageNet mean, nearly the same standard deviation (authors' probe code).*

### ISIC 2019 (natural hair): AUROC, mean of five folds [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | M0, trained inside, rev_inside | 0.489 [0.447, 0.530] | 0.503 [0.460, 0.543] | 0.467 [0.424, 0.507] |
| * | M0, trained inside, rev_outside | 0.799 [0.761, 0.833] | 0.802 [0.764, 0.836] | 0.782 [0.742, 0.819] |
| * | M0, trained inside, corr_inside | 0.946 [0.935, 0.956] | 0.943 [0.932, 0.952] | 0.946 [0.936, 0.956] |
| * | M0, trained inside, corr_outside | 0.668 [0.624, 0.707] | 0.632 [0.590, 0.672] | 0.674 [0.632, 0.712] |
| * | M0, trained inside, clean | 0.736 [0.712, 0.760] | 0.745 [0.720, 0.768] | 0.736 [0.711, 0.759] |
| * | M0, trained outside, rev_inside | 0.746 [0.712, 0.779] | 0.806 [0.775, 0.834] | 0.771 [0.737, 0.803] |
| * | M0, trained outside, rev_outside | 0.549 [0.508, 0.591] | 0.557 [0.514, 0.598] | 0.527 [0.483, 0.568] |
| * | M0, trained outside, corr_inside | 0.716 [0.688, 0.742] | 0.711 [0.685, 0.737] | 0.744 [0.720, 0.766] |
| * | M0, trained outside, corr_outside | 0.893 [0.870, 0.914] | 0.881 [0.856, 0.903] | 0.888 [0.864, 0.910] |
| * | M0, trained outside, clean | 0.624 [0.597, 0.649] | 0.636 [0.611, 0.662] | 0.645 [0.619, 0.670] |
| * | N0, trained inside, rev_inside | 0.497 [0.453, 0.539] | 0.522 [0.480, 0.562] | 0.448 [0.408, 0.488] |
| * | N0, trained inside, rev_outside | 0.642 [0.591, 0.691] | 0.718 [0.670, 0.762] | 0.598 [0.549, 0.644] |
| * | N0, trained inside, corr_inside | 0.954 [0.943, 0.963] | 0.953 [0.943, 0.962] | 0.946 [0.935, 0.956] |
| * | N0, trained inside, corr_outside | 0.811 [0.776, 0.841] | 0.776 [0.738, 0.812] | 0.779 [0.740, 0.814] |
| * | N0, trained inside, clean | 0.723 [0.698, 0.748] | 0.778 [0.753, 0.801] | 0.704 [0.678, 0.729] |
| * | N0, trained outside, rev_inside | 0.594 [0.554, 0.633] | 0.669 [0.631, 0.705] | 0.521 [0.483, 0.562] |
| * | N0, trained outside, rev_outside | 0.371 [0.335, 0.409] | 0.458 [0.418, 0.499] | 0.344 [0.306, 0.382] |
| * | N0, trained outside, corr_inside | 0.865 [0.844, 0.884] | 0.884 [0.867, 0.900] | 0.875 [0.856, 0.891] |
| * | N0, trained outside, corr_outside | 0.933 [0.915, 0.948] | 0.941 [0.925, 0.954] | 0.935 [0.917, 0.950] |
| * | N0, trained outside, clean | 0.631 [0.607, 0.656] | 0.672 [0.649, 0.695] | 0.626 [0.601, 0.652] |

### ISIC 2019 (natural hair): Loss (outside minus inside) [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | loss of M0, trained with hair inside | 0.310 [0.272, 0.347] | 0.299 [0.261, 0.337] | 0.315 [0.275, 0.354] |
| * | loss of M0, trained with hair outside | -0.197 [-0.229, -0.164] | -0.249 [-0.282, -0.216] | -0.244 [-0.276, -0.213] |
| * | loss of N0, trained with hair inside | 0.145 [0.107, 0.182] | 0.196 [0.156, 0.234] | 0.149 [0.110, 0.186] |
| * | loss of N0, trained with hair outside | -0.222 [-0.254, -0.189] | -0.210 [-0.242, -0.177] | -0.177 [-0.210, -0.145] |

### ISIC 2019 (natural hair): Interaction of N0, and masking against the whole image [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | I of N0 | 0.368 [0.327, 0.405] | 0.407 [0.363, 0.448] | 0.326 [0.286, 0.365] |
| * | M0 - N0, hair inside | -0.008 [-0.026, 0.011] | -0.019 [-0.038, -0.000] | 0.019 [-0.003, 0.039] |
| * | M0 - N0, hair outside | 0.177 [0.148, 0.208] | 0.098 [0.066, 0.130] | 0.182 [0.152, 0.213] |
| * | (M0 - N0) with hair outside minus (M0 - N0) with hair inside | 0.185 [0.153, 0.218] | 0.117 [0.082, 0.153] | 0.164 [0.128, 0.200] |

### ISIC 2019 (natural hair): Balanced accuracy at 0.5 [95 % interval]

| Label | Quantity | PanDerm-L (A74, A79) | DermLIP PanDerm-B | DINOv2-L |
|---|---|---|---|---|
| * | M0, trained inside, unmodified, no hair | 0.574 [0.557, 0.590] | 0.582 [0.565, 0.599] | 0.580 [0.563, 0.596] |
| * | M0, trained outside, unmodified, no hair | 0.542 [0.530, 0.554] | 0.543 [0.530, 0.555] | 0.541 [0.529, 0.554] |
| * | N0, trained inside, unmodified, no hair | 0.569 [0.553, 0.586] | 0.586 [0.570, 0.604] | 0.568 [0.553, 0.584] |
| * | N0, trained outside, unmodified, no hair | 0.523 [0.510, 0.536] | 0.560 [0.542, 0.579] | 0.533 [0.518, 0.549] |
| * | M0, trained inside, correlated, hair inside | 0.815 [0.795, 0.834] | 0.802 [0.781, 0.821] | 0.819 [0.798, 0.837] |
| * | M0, trained outside, correlated, hair inside | 0.539 [0.528, 0.551] | 0.531 [0.521, 0.541] | 0.531 [0.521, 0.541] |
| * | N0, trained inside, correlated, hair inside | 0.819 [0.798, 0.837] | 0.820 [0.800, 0.838] | 0.816 [0.795, 0.835] |
| * | N0, trained outside, correlated, hair inside | 0.613 [0.596, 0.630] | 0.627 [0.608, 0.645] | 0.631 [0.612, 0.649] |
| * | M0, trained inside, correlated, hair outside | 0.536 [0.516, 0.557] | 0.528 [0.510, 0.548] | 0.531 [0.512, 0.552] |
| * | M0, trained outside, correlated, hair outside | 0.695 [0.660, 0.729] | 0.688 [0.654, 0.724] | 0.695 [0.658, 0.730] |
| * | N0, trained inside, correlated, hair outside | 0.554 [0.529, 0.579] | 0.578 [0.548, 0.610] | 0.560 [0.535, 0.585] |
| * | N0, trained outside, correlated, hair outside | 0.751 [0.714, 0.787] | 0.768 [0.733, 0.800] | 0.768 [0.734, 0.800] |
| * | M0, trained inside, reversed, hair inside | 0.510 [0.484, 0.535] | 0.523 [0.496, 0.550] | 0.503 [0.477, 0.529] |
| * | M0, trained outside, reversed, hair inside | 0.560 [0.543, 0.579] | 0.561 [0.544, 0.579] | 0.561 [0.543, 0.579] |
| * | N0, trained inside, reversed, hair inside | 0.518 [0.490, 0.545] | 0.523 [0.497, 0.550] | 0.480 [0.457, 0.504] |
| * | N0, trained outside, reversed, hair inside | 0.521 [0.508, 0.535] | 0.540 [0.521, 0.561] | 0.510 [0.494, 0.529] |
| * | M0, trained inside, reversed, hair outside | 0.561 [0.537, 0.585] | 0.555 [0.531, 0.580] | 0.566 [0.542, 0.591] |
| * | M0, trained outside, reversed, hair outside | 0.539 [0.514, 0.566] | 0.546 [0.521, 0.573] | 0.535 [0.508, 0.562] |
| * | N0, trained inside, reversed, hair outside | 0.566 [0.535, 0.595] | 0.574 [0.545, 0.603] | 0.540 [0.519, 0.563] |
| * | N0, trained outside, reversed, hair outside | 0.419 [0.398, 0.441] | 0.467 [0.440, 0.494] | 0.403 [0.380, 0.427] |

### ISIC 2019 (natural hair): I in each test fold

| Label | Encoder | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|
| * | PanDerm-L (A74, A79) | 0.620 | 0.488 | 0.549 | 0.587 | 0.290 |
| * | DermLIP PanDerm-B | 0.653 | 0.575 | 0.598 | 0.566 | 0.349 |
| * | DINOv2-L | 0.607 | 0.636 | 0.558 | 0.650 | 0.345 |
