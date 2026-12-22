# A76 — PanDerm's standard classifier against T4 in the disc test (PDLOC-20261222-v1)

**Primary result, HIBA: T4 higher.** With the disc inside the lesion, T4 − P-in = 0.359, 97.5 % interval [0.309, 0.416] (AUROC 0.901 against 0.542). *
**Primary result, MSKCC: T4 higher.** T4 − P-in = 0.598 [0.577, 0.618] (0.785 against 0.187). *

Trained on the same biased images, PanDerm's standard classifier lost discrimination when the disc lay inside the lesion, whereas T4 kept it, in both cohorts.

**T4 against P-clean on clean images** *: HIBA +0.022 [0.008, 0.037] (0.900 against 0.878); MSKCC +0.018 [0.009, 0.028] (0.786 against 0.768). P-clean is not higher than T4 on clean images in either dataset.
With the disc inside, however, **P-clean is higher than T4 on MSKCC**: T4 − P-clean = −0.027 [−0.037, −0.018] (0.785 against 0.812); on HIBA they are not separated (+0.013 [−0.002, 0.028]).

**T4 against P-3v** (PanDerm's probe trained on the same three versions) *:

| Label | Images | HIBA | MSKCC |
|---|---|---|---|
| * | clean | +0.020 [0.006, 0.035] | +0.021 [0.011, 0.030] |
| * | disc inside | +0.014 [−0.0002, 0.029], not separated | +0.022 [0.012, 0.031] |
| * | disc outside | +0.022 [0.007, 0.037] | +0.022 [0.012, 0.031] |

**Most of the gain over P-in comes from training on the three versions, not from T4's erasure or consistency parts.** P-3v alone recovers 0.345 of the 0.359 (HIBA) and 0.576 of the 0.598 (MSKCC). On HIBA with the disc inside, T4 and P-3v are not
separated, so there the registered statement applies in full: the gain over P-in is explained by training on the three versions. Elsewhere T4 stays about 0.02 higher, but this study cannot credit that to erasure or consistency: T4 also uses 8-view features
from four feature blocks and a setting chosen on validation folds, while the probe uses one view, one feature and a fixed cost. The gap is about as large on clean images as with a disc.

## Always stated with these results
- **T4 uses PanDerm's encoder.** The comparison is between ways of training a classifier on it, in this disc test only.
- PanDerm's classifier was not designed to resist shortcuts. T4 was given clean and marked copies and the disc's presence label.
- This is an added comparison, not a confirmatory test: A74's T4 results were known and the direction was expected. Every row is marked "*". A74's results and verdicts do not change.

## Tables
AUROC, mean of five folds. "Disc inside / outside" uses the reversed assignment (disc mostly on benign images); intervals are 95 % unless stated, 10,000 valid draws in every row.

### HIBA

1,219 test images, 193 melanomas, 581 groups.

| Label | Classifier | Clean | Disc outside | Disc inside |
|---|---|---|---|---|
| * | P-in | 0.873 [0.834, 0.901] | 0.699 [0.642, 0.743] | 0.542 [0.475, 0.596] |
| * | P-out | 0.878 [0.841, 0.906] | 0.766 [0.713, 0.805] | 0.774 [0.721, 0.813] |
| * | P-clean | 0.878 [0.840, 0.907] | 0.872 [0.832, 0.902] | 0.889 [0.853, 0.915] |
| * | P-3v | 0.880 [0.843, 0.908] | 0.879 [0.841, 0.907] | 0.887 [0.850, 0.915] |
| * | T4 | 0.900 [0.864, 0.926] | 0.901 [0.864, 0.927] | 0.901 [0.865, 0.927] |

| Label | Contrast (AUROC) | Estimate [interval] | Result |
|---|---|---|---|
| * | **Primary: T4 - P-in, disc inside** | 0.359 [0.309, 0.416] (97.5 %) | T4 higher |
| * | T4 - P-out, disc outside | 0.135 [0.112, 0.165] (95 %) | |
| * | T4 - P-clean, clean images | 0.022 [0.008, 0.037] (95 %) | |
| * | T4 - P-clean, disc inside | 0.013 [-0.002, 0.028] (95 %) | |
| * | T4 - P-clean, disc outside | 0.028 [0.013, 0.045] (95 %) | |
| * | T4 - P-3v, clean images | 0.020 [0.006, 0.035] (95 %) | |
| * | T4 - P-3v, disc inside | 0.014 [-0.000, 0.029] (95 %) | |
| * | T4 - P-3v, disc outside | 0.022 [0.007, 0.037] (95 %) | |
| * | P-3v - P-in, disc inside | 0.345 [0.303, 0.395] (95 %) | |
| * | location loss P-in (outside - inside) | 0.157 [0.131, 0.186] (95 %) | |
| * | location loss P-out (outside - inside) | -0.008 [-0.024, 0.008] (95 %) | |
| * | location loss P-clean (outside - inside) | -0.016 [-0.024, -0.009] (95 %) | |
| * | location loss P-3v (outside - inside) | -0.008 [-0.013, -0.004] (95 %) | |
| * | location loss T4 (outside - inside) | -0.001 [-0.003, 0.002] (95 %) | |

Visible-disc subset: 647 images, 180 melanomas, 399 marked (7 melanomas).

| Label | Contrast (AUROC) | Estimate [95 % interval] |
|---|---|---|
| * | T4 - P-out, disc outside | 0.193 [0.162, 0.231] |
| * | T4 - P-clean, disc outside | 0.025 [0.008, 0.043] |
| * | T4 - P-3v, clean images | 0.013 [-0.002, 0.029] |
| * | T4 - P-3v, disc inside | 0.006 [-0.009, 0.022] |
| * | T4 - P-3v, disc outside | 0.017 [0.001, 0.034] |
| * | P-3v - P-in, disc inside | 0.339 [0.296, 0.387] |

### MSKCC

6,818 test images, 2,386 melanomas, 3,821 groups.

| Label | Classifier | Clean | Disc outside | Disc inside |
|---|---|---|---|---|
| * | P-in | 0.724 [0.703, 0.744] | 0.421 [0.399, 0.443] | 0.187 [0.171, 0.204] |
| * | P-out | 0.749 [0.729, 0.768] | 0.456 [0.434, 0.478] | 0.392 [0.370, 0.414] |
| * | P-clean | 0.768 [0.749, 0.786] | 0.780 [0.761, 0.798] | 0.812 [0.795, 0.828] |
| * | P-3v | 0.766 [0.746, 0.784] | 0.766 [0.746, 0.784] | 0.763 [0.743, 0.782] |
| * | T4 | 0.786 [0.768, 0.804] | 0.787 [0.769, 0.805] | 0.785 [0.766, 0.802] |

| Label | Contrast (AUROC) | Estimate [interval] | Result |
|---|---|---|---|
| * | **Primary: T4 - P-in, disc inside** | 0.598 [0.577, 0.618] (97.5 %) | T4 higher |
| * | T4 - P-out, disc outside | 0.331 [0.316, 0.347] (95 %) | |
| * | T4 - P-clean, clean images | 0.018 [0.009, 0.028] (95 %) | |
| * | T4 - P-clean, disc inside | -0.027 [-0.037, -0.018] (95 %) | |
| * | T4 - P-clean, disc outside | 0.008 [-0.001, 0.017] (95 %) | |
| * | T4 - P-3v, clean images | 0.021 [0.011, 0.030] (95 %) | |
| * | T4 - P-3v, disc inside | 0.022 [0.012, 0.031] (95 %) | |
| * | T4 - P-3v, disc outside | 0.022 [0.012, 0.031] (95 %) | |
| * | P-3v - P-in, disc inside | 0.576 [0.559, 0.594] (95 %) | |
| * | location loss P-in (outside - inside) | 0.234 [0.220, 0.248] (95 %) | |
| * | location loss P-out (outside - inside) | 0.064 [0.051, 0.076] (95 %) | |
| * | location loss P-clean (outside - inside) | -0.033 [-0.037, -0.029] (95 %) | |
| * | location loss P-3v (outside - inside) | 0.003 [0.000, 0.005] (95 %) | |
| * | location loss T4 (outside - inside) | 0.003 [0.001, 0.004] (95 %) | |

Visible-disc subset: 4,422 images, 2,238 melanomas, 1,812 marked (103 melanomas).

| Label | Contrast (AUROC) | Estimate [95 % interval] |
|---|---|---|
| * | T4 - P-out, disc outside | 0.462 [0.443, 0.480] |
| * | T4 - P-clean, disc outside | 0.002 [-0.008, 0.012] |
| * | T4 - P-3v, clean images | 0.015 [0.005, 0.025] |
| * | T4 - P-3v, disc inside | 0.015 [0.005, 0.025] |
| * | T4 - P-3v, disc outside | 0.021 [0.011, 0.031] |
| * | P-3v - P-in, disc inside | 0.560 [0.540, 0.580] |

## Reading the other rows
- **P-clean and P-3v score higher with the disc inside than on clean images in some rows** (P-clean on MSKCC 0.768 clean, 0.812 inside). Those two test sets hold the same images and labels, so this is an effect of the disc, not of easier images. A likely reason
  is that the disc lowers P-clean's melanoma score and in the reversed test it lies mostly on benign images; this was not tested. It also means that P-clean's lead over T4 there is not evidence of better melanoma recognition, and its clean AUROC is lower.
- **P-out on MSKCC is far below chance with the disc outside (0.456) and inside (0.392).** On the whole image an outside disc is a shortcut too.
- **Discs outside the crop.** PanDerm's transform keeps the central square, so 345 of 971 (HIBA) and 1,368 of 4,208 (MSKCC) outside discs are not visible at all, and 6 and 23 inside discs. The outside contrasts on all images are therefore diluted; on the visible-disc subset T4 − P-out
  rises to 0.193 and 0.462. The subset keeps only 7 marked melanomas in HIBA.
- **Patient separation** cannot be guaranteed for the 1,966 MSKCC images without a patient ID, as in A74.

## Checks
- Parity on the released splits, `linear_eval.py` unmodified: HIBA 0.9492 (earlier 0.9492), MSKCC 0.7584 (earlier 0.7583); limit 0.005.
- Every input array equalled its audited A74 hash. Test rows, order and labels equal A74's T4 predictions; training rows equal T4's; no test or validation row reached a fit. T4's AUROCs and intervals recomputed from the saved predictions equal the A74 report. 11 tests pass.
- `choices.json` was pushed (`d443859`) and checked against the remote before scoring. Each dataset was scored once (17:04:04 and 17:04:20 UTC).
- Statistics recomputed from the saved predictions are identical, and the CSV files were rebuilt byte for byte.

## Deviations and choices
- No deviation from the protocol.
- Left open by the protocol and fixed before any fit: seed 0 for `train_linear_probe` (the value `linear_eval.py` passes; the function's default is 100), and which contrasts the subset repeats (every outside contrast and every contrast with P-3v).
- A75's launcher was held for 15 minutes between two of its runs (16:48–17:03 UTC). No A75 run was stopped or changed. Added cost about US$0.03.
