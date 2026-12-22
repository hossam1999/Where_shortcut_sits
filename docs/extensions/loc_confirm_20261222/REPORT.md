the interaction was confirmed in two further cohorts

# A74 — disc location and masking in HIBA and MSKCC (LOC-CONF-20261222-v1)

Registration: `PROTOCOL.md` (with addendum 1); log: `STATUS.md`. HIBA and MSKCC were scored once each, after `choices.json` was pushed and verified. Rows "pre-registered" are H1 and H2; all others are "*".
**Clean images of both datasets had been scored before, in A73 Step 3.** Discs on these images had not.

- **H1 passes in both datasets.** A classifier trained on lesion-only (masked) images fails on a disc inside the lesion if the disc was inside the lesion in training, and does not if it was outside.
  Interaction: HIBA 0.417 [0.367, 0.471], MSKCC 0.558 [0.537, 0.579] (97.5 % intervals).
- **H2 passes in both datasets.** A1-in loses more than T4: HIBA 0.418 [0.369, 0.470], MSKCC 0.508 [0.488, 0.528].
- **Reading the MSKCC interaction.** 0.047 of the 0.558 comes from A1-out scoring *higher* with the disc inside (0.798) than outside (0.751). In the test images the disc sits mostly on benign lesions. The loss of A1-in alone is 0.511.
- **T4 on MSKCC** has a very small but non-zero location loss, 0.003 [0.001, 0.004].
- The disc is synthetic. Nothing here is a diagnosis-level, clinical or patient-benefit claim.

## Results
Intervals are 95 % unless stated; 10,000 paired draws, groups resampled within folds.

### HIBA

1,219 images, 193 melanomas, 581 groups, 971 marked test images. Images without a patient ID: 0 of 1,219.

| Label | Classifier | AUROC, disc outside | AUROC, disc inside | AUROC, clean | Location loss (outside − inside) |
|---|---|---|---|---|---|
| * | A1-in | 0.884 [0.843, 0.911] | 0.467 [0.399, 0.523] | 0.884 [0.843, 0.911] | 0.417 [0.374, 0.464] |
| * | A1-out | 0.904 [0.868, 0.928] | 0.904 [0.868, 0.930] | 0.904 [0.868, 0.928] | -0.000 [-0.005, 0.005] |
| * | T4 | 0.901 [0.864, 0.927] | 0.901 [0.865, 0.927] | 0.900 [0.864, 0.926] | -0.001 [-0.003, 0.002] |
| * | T0 | 0.753 [0.699, 0.794] | 0.649 [0.585, 0.699] | 0.897 [0.862, 0.922] | 0.104 [0.083, 0.129] |

| Label | Test | Estimate | 97.5 % interval | Valid draws | Result |
|---|---|---|---|---|---|
| pre-registered | H1: I = loss(A1-in) - loss(A1-out) | 0.417 | [0.367, 0.471] | 10,000 | pass |
| pre-registered | H2: loss(A1-in) - loss(T4) | 0.418 | [0.369, 0.470] | 10,000 | pass |

> **Limit of the encoder's crop (applies to H2 and to the losses of T4 and T0).** PanDerm-L sees only the central square of a photograph (Resize 256, CenterCrop 224). On 345 of 971 marked test images the outside disc was not visible at all to the whole-image view. This makes T4's location loss look larger, not smaller, so it does not favour H2. Robustness to outside discs cannot be claimed for images where the disc was not visible.

* Neutral minus black disc, inside, A1-in: 0.264 [0.235, 0.292]. Informativeness: the 95 % intervals of both A1 clean AUROCs stay above 0.5.

| Label | Classifier | Version | Balanced accuracy | Sensitivity | Specificity (all at 0.5) |
|---|---|---|---|---|---|
| * | A1-in | clean | 0.580 [0.551, 0.612] | 0.166 [0.106, 0.230] | 0.995 [0.990, 0.999] |
| * | A1-in | inside | 0.532 [0.493, 0.568] | 0.233 [0.165, 0.304] | 0.832 [0.796, 0.859] |
| * | A1-in | outside | 0.580 [0.551, 0.612] | 0.166 [0.106, 0.230] | 0.995 [0.990, 0.999] |
| * | A1-in | neutral inside | 0.581 [0.547, 0.615] | 0.202 [0.136, 0.273] | 0.960 [0.943, 0.972] |
| * | A1-in | neutral outside | 0.580 [0.551, 0.612] | 0.166 [0.106, 0.230] | 0.995 [0.990, 0.999] |
| * | A1-out | clean | 0.714 [0.669, 0.758] | 0.456 [0.368, 0.546] | 0.972 [0.957, 0.983] |
| * | A1-out | inside | 0.716 [0.671, 0.761] | 0.451 [0.362, 0.541] | 0.981 [0.971, 0.990] |
| * | A1-out | outside | 0.714 [0.669, 0.758] | 0.456 [0.368, 0.546] | 0.972 [0.957, 0.983] |
| * | T4 | clean | 0.714 [0.672, 0.753] | 0.456 [0.373, 0.534] | 0.972 [0.957, 0.984] |
| * | T4 | inside | 0.717 [0.675, 0.757] | 0.462 [0.379, 0.541] | 0.973 [0.959, 0.985] |
| * | T4 | outside | 0.714 [0.672, 0.753] | 0.456 [0.373, 0.534] | 0.972 [0.957, 0.984] |
| * | T0 | clean | 0.647 [0.607, 0.689] | 0.306 [0.226, 0.389] | 0.988 [0.979, 0.995] |
| * | T0 | inside | 0.603 [0.557, 0.646] | 0.368 [0.286, 0.452] | 0.839 [0.800, 0.867] |
| * | T0 | outside | 0.628 [0.585, 0.670] | 0.337 [0.255, 0.423] | 0.919 [0.893, 0.938] |

| Label | Fold | I | loss A1-in | loss A1-out | loss T4 |
|---|---|---|---|---|---|
| * | 0 | 0.461 | 0.467 | 0.005 | 0.000 |
| * | 1 | 0.444 | 0.435 | -0.009 | -0.004 |
| * | 2 | 0.423 | 0.409 | -0.013 | 0.001 |
| * | 3 | 0.394 | 0.400 | 0.005 | -0.002 |
| * | 4 | 0.364 | 0.374 | 0.010 | 0.002 |


### MSKCC

6,818 images, 2386 melanomas, 3,821 groups, 4,208 marked test images. Images without a patient ID: 1,966 of 6,818; patient separation cannot be guaranteed for them.

| Label | Classifier | AUROC, disc outside | AUROC, disc inside | AUROC, clean | Location loss (outside − inside) |
|---|---|---|---|---|---|
| * | A1-in | 0.713 [0.691, 0.733] | 0.202 [0.185, 0.219] | 0.713 [0.691, 0.733] | 0.511 [0.494, 0.529] |
| * | A1-out | 0.751 [0.731, 0.770] | 0.798 [0.780, 0.815] | 0.751 [0.731, 0.770] | -0.047 [-0.054, -0.040] |
| * | T4 | 0.787 [0.769, 0.805] | 0.785 [0.766, 0.802] | 0.786 [0.768, 0.804] | 0.003 [0.001, 0.004] |
| * | T0 | 0.474 [0.452, 0.496] | 0.295 [0.274, 0.316] | 0.765 [0.745, 0.784] | 0.180 [0.169, 0.191] |

| Label | Test | Estimate | 97.5 % interval | Valid draws | Result |
|---|---|---|---|---|---|
| pre-registered | H1: I = loss(A1-in) - loss(A1-out) | 0.558 | [0.537, 0.579] | 10,000 | pass |
| pre-registered | H2: loss(A1-in) - loss(T4) | 0.508 | [0.488, 0.528] | 10,000 | pass |

> **Limit of the encoder's crop (applies to H2 and to the losses of T4 and T0).** PanDerm-L sees only the central square of a photograph (Resize 256, CenterCrop 224). On 1,368 of 4,208 marked test images the outside disc was not visible at all to the whole-image view. This makes T4's location loss look larger, not smaller, so it does not favour H2. Robustness to outside discs cannot be claimed for images where the disc was not visible.

* Neutral minus black disc, inside, A1-in: 0.224 [0.210, 0.238]. Informativeness: the 95 % intervals of both A1 clean AUROCs stay above 0.5.

| Label | Classifier | Version | Balanced accuracy | Sensitivity | Specificity (all at 0.5) |
|---|---|---|---|---|---|
| * | A1-in | clean | 0.538 [0.527, 0.551] | 0.087 [0.064, 0.112] | 0.990 [0.986, 0.993] |
| * | A1-in | inside | 0.252 [0.237, 0.267] | 0.176 [0.151, 0.201] | 0.328 [0.312, 0.345] |
| * | A1-in | outside | 0.538 [0.527, 0.551] | 0.087 [0.064, 0.112] | 0.990 [0.986, 0.993] |
| * | A1-in | neutral inside | 0.485 [0.471, 0.500] | 0.114 [0.090, 0.141] | 0.855 [0.841, 0.869] |
| * | A1-in | neutral outside | 0.538 [0.527, 0.551] | 0.087 [0.064, 0.112] | 0.990 [0.986, 0.993] |
| * | A1-out | clean | 0.661 [0.643, 0.678] | 0.482 [0.450, 0.514] | 0.839 [0.823, 0.854] |
| * | A1-out | inside | 0.677 [0.660, 0.694] | 0.458 [0.427, 0.489] | 0.896 [0.883, 0.909] |
| * | A1-out | outside | 0.661 [0.643, 0.678] | 0.482 [0.450, 0.514] | 0.839 [0.823, 0.854] |
| * | T4 | clean | 0.689 [0.671, 0.706] | 0.532 [0.499, 0.564] | 0.846 [0.830, 0.861] |
| * | T4 | inside | 0.686 [0.668, 0.704] | 0.532 [0.499, 0.564] | 0.840 [0.823, 0.856] |
| * | T4 | outside | 0.690 [0.672, 0.708] | 0.533 [0.500, 0.565] | 0.848 [0.832, 0.863] |
| * | T0 | clean | 0.594 [0.578, 0.610] | 0.223 [0.191, 0.254] | 0.966 [0.958, 0.973] |
| * | T0 | inside | 0.335 [0.318, 0.353] | 0.299 [0.268, 0.330] | 0.372 [0.354, 0.390] |
| * | T0 | outside | 0.455 [0.437, 0.473] | 0.268 [0.237, 0.299] | 0.642 [0.626, 0.659] |

| Label | Fold | I | loss A1-in | loss A1-out | loss T4 |
|---|---|---|---|---|---|
| * | 0 | 0.612 | 0.550 | -0.062 | 0.001 |
| * | 1 | 0.460 | 0.474 | 0.014 | 0.004 |
| * | 2 | 0.560 | 0.510 | -0.050 | 0.000 |
| * | 3 | 0.571 | 0.497 | -0.074 | 0.006 |
| * | 4 | 0.585 | 0.523 | -0.062 | 0.001 |

## Descriptive analysis on images with a visible disc ("*", no verdict)
Added by the author and pushed before any test score existed. Kept: all unmarked test images, and the marked ones whose disc bounding box is at least half visible after the crop at both positions. Same predictions, estimate, bootstrap and
seed; no refit; no effect on H1 or H2. HIBA keeps only 7 marked melanomas, so its rows say little about the disc on melanomas.

**HIBA** — 647 of 1,219 test images, 180 melanomas; marked images kept 399 of 971 (7 melanomas).

| Label | Quantity | Estimate [95 % interval] |
|---|---|---|
| * | auroc A1-in, disc outside | 0.901 [0.865, 0.929] |
| * | auroc A1-in, disc inside | 0.493 [0.426, 0.552] |
| * | auroc A1-out, disc outside | 0.914 [0.881, 0.940] |
| * | auroc A1-out, disc inside | 0.917 [0.883, 0.943] |
| * | auroc T4, disc outside | 0.906 [0.872, 0.933] |
| * | auroc T0, disc outside | 0.648 [0.587, 0.702] |
| * | auroc T4, disc inside | 0.908 [0.874, 0.935] |
| * | auroc T0, disc inside | 0.668 [0.608, 0.720] |
| * | loss A1-in | 0.408 [0.363, 0.457] |
| * | loss A1-out | -0.003 [-0.009, 0.003] |
| * | loss T4 | -0.002 [-0.006, 0.001] |
| * | loss T0 | -0.020 [-0.036, -0.003] |
| * | I = loss(A1-in) - loss(A1-out) | 0.412 [0.365, 0.461] |
| * | loss(A1-in) - loss(T4) | 0.411 [0.365, 0.459] |

**MSKCC** — 4,422 of 6,818 test images, 2,238 melanomas; marked images kept 1,812 of 4,208 (103 melanomas).

| Label | Quantity | Estimate [95 % interval] |
|---|---|---|
| * | auroc A1-in, disc outside | 0.746 [0.724, 0.766] |
| * | auroc A1-in, disc inside | 0.239 [0.219, 0.258] |
| * | auroc A1-out, disc outside | 0.770 [0.749, 0.790] |
| * | auroc A1-out, disc inside | 0.830 [0.812, 0.847] |
| * | auroc T4, disc outside | 0.803 [0.784, 0.821] |
| * | auroc T0, disc outside | 0.353 [0.329, 0.377] |
| * | auroc T4, disc inside | 0.800 [0.781, 0.818] |
| * | auroc T0, disc inside | 0.336 [0.313, 0.360] |
| * | loss A1-in | 0.508 [0.489, 0.527] |
| * | loss A1-out | -0.060 [-0.068, -0.052] |
| * | loss T4 | 0.002 [0.000, 0.004] |
| * | loss T0 | 0.017 [0.012, 0.021] |
| * | I = loss(A1-in) - loss(A1-out) | 0.567 [0.547, 0.589] |
| * | loss(A1-in) - loss(T4) | 0.505 [0.486, 0.524] |

The interaction and the H2 contrast stay close to the full-set values in both datasets. T0's loss disappears in HIBA and nearly so in MSKCC: when both discs are visible, T0 is misled at either position. This suggests that its full-set loss
mostly reflects outside discs it could not see. T4's loss stays near zero on these images, where both discs were at least half visible.

## Checks
- **Code parity on PAD-UFES-20:** not possible here (those features do not exist on this machine). The run relies on the 41 synthetic tests, all passing: 36 for the registered code (separation of groups, same marked images at both positions, I = 0 for
  identical classifiers, signs, label shuffling), 5 for the added subset analysis.
- **Overlap with ISIC 2018 / 2019:** MSKCC 1,726 and 1,907, HIBA 0, as registered.
- **Render audit:** 4,380 (HIBA) and 22,052 (MSKCC) renders; no pixel changed outside the disc.
- **Outside disc removed by the mask:** the masked input differs from clean for 2 of 971 (HIBA) and 2 of 4,208 (MSKCC) marked test images; largest feature difference 0.054 in both, on features up to 21. Identical inputs gave identical features.
- **Inside disc not visible to the encoder:** 6 of 971 and 23 of 4,208 marked test images.
- **Selection:** 10 dataset-folds, 0 failed settings. Each refit had exactly the weights frozen in `choices.json`.
- **GPU against CPU,** one PanDerm-L batch: largest difference 0.00012 on values up to 403.
- **Regeneration:** statistics recomputed from the saved private predictions are identical (63 rows per dataset, plus the subset analysis), and the CSV files rebuild byte for byte.

## Groups and patient identity
Groups are patients where a patient ID exists. HIBA: every image has one. MSKCC: 1,966 of the 6,818 images have no patient ID, and 1,058 of these have no lesion ID either. **Patient separation cannot be guaranteed for them.**

## Deviations and events
1. **Addendum 1** (before any fit): groups that share a lesion ID are merged and the folds rebuilt. HIBA unchanged; MSKCC 3,951 → 3,948 groups before the placement filter.
2. **Lesion U-Net:** a retrained copy, held-out Dice 0.942 (earlier copy 0.942). Its HAM10000 masks came from the dataset author's Kaggle set, with approval; names and sizes equal the earlier copy, contents could not be compared.
3. **Crashes before any fit,** fixed without changing a registered choice: rows could not be passed to the placement workers; an import check named a module that is loaded later.
4. **Order:** to use all hardware, selection of a dataset started once the hashes of the features it reads were pushed, while the neutral-disc features were still being extracted. The freeze waited for everything.
5. No rerun of scoring, and no change after a score.

New spend: about US$1.97 (estimate from time at US$0.1268/h and measured traffic), limit US$3.
