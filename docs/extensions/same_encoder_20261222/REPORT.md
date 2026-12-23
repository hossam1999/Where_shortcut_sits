# A78 — T4's training method on CPT's and EPVT's own pretrained encoders (SAMEENC-20261222-v1)

**E1: With CPT's own pretrained encoder, T4 still exceeded our reproduction of CPT.** ISIC 2018 trap sets, mean of five splits: T4 − CPT = 0.038, 97.5 % interval [0.001, 0.074] (AUROC 0.661 against 0.623). *

**E2: With EPVT's own pretrained encoder, our reproduction of EPVT exceeded T4.** ISIC 2019, bias 1, split 1: T4 − EPVT = −0.040, 97.5 % interval [−0.058, −0.022] (0.657 against 0.696). *

**Against EPVT, T4's lead therefore depends on the dermatology encoder.** With PanDerm-L, T4 was 0.030 above EPVT (A77); with EPVT's pretrained weights it is 0.040 below. This is the registered consequence of E2 for the paper.

## Reading the result
- **E1 is close to the line.** Its lower limit is 0.0013. The interval of the single split includes 0 in splits 2 and 5, and split 4, where CPT is weakest, contributes most (0.087).
- **What the dermatology encoder adds to T4:** 0.070 [0.054, 0.085] on ISIC 2019, and 0.027 [−0.002, 0.058] on ISIC 2018, where the interval includes 0.
- **Erasure helps on both general encoders, by about as much as on PanDerm-L.** T4 − T3 is 0.267 [0.228, 0.306] on CPT's encoder and 0.147 [0.137, 0.158] on EPVT's; with PanDerm-L the values were 0.232 on ISIC 2018 (T4B) and 0.138 on ISIC 2019, split 1 (A77).
  Without erasure, the classifiers on these encoders are at chance on ISIC 2019 (0.510) and well below it on ISIC 2018 (0.394).
- **EPVT trains its whole encoder; T4 keeps it frozen.** E2 starts from the same pretrained weights but does not end with the same encoder. Training the encoder may be what puts EPVT ahead; this study cannot tell.
- **On test images whose lesion is not in training, T4 and EPVT are not separated** (−0.011 [−0.034, 0.013], 95 %, descriptive).
- **Decisions at 0.5 are poor.** On CPT's encoder T4 finds only 7 to 15 % of the melanomas at that threshold. The results above are about ranking.
- Each encoder was tested on one benchmark only, so differences between E1 and E2 cannot be assigned to the encoder, the benchmark or the competitor.

## Always stated with these results
- T4 uses artifact labels, lesion masks for its training views and 8 views per image. CPT uses one artifact label and one view; EPVT uses artifact labels as domains and one view.
- For ISIC 2018, T4 sees the centre square of the photograph (P16's images) and CPT the whole photograph resized.
- Same pretrained weights do not make the methods equal in training cost or tuning.
- CPT passed A75's reproduction gate (0.641 against the published 0.649 on split 5). EPVT and CPT are our own reproductions, and our EPVT is 0.050 below its published value.
- Both benchmarks had been used in this project. Every row is marked "*".

## Tables
"T4", "T3" and "N0" are on the ViT-B/16 named in the heading; "T4 with PanDerm-L" uses the saved predictions of A75 and A77. Intervals: 10,000 valid draws in every row; E1 with one weight per image (seed 20261223), E2 with one weight per lesion group and resampled EPVT seeds (seed 20261225).

### Primary contrasts

| Label | Question | Unit | Difference [97.5 % interval] | Result |
|---|---|---|---|---|
| * | E1: T4 on CPT's encoder - CPT, mean of splits 1-5 | images | +0.038 [+0.001, +0.074] | With CPT's own pretrained encoder, T4 still exceeded our reproduction of CPT |
| * | E2: T4 on EPVT's encoder - EPVT, bias 1, split 1 | lesion groups | -0.040 [-0.058, -0.022] | With EPVT's own pretrained encoder, our reproduction of EPVT exceeded T4 |
| * | E2: T4 on EPVT's encoder - EPVT, bias 1, split 1 | images | -0.040 [-0.055, -0.025] | With EPVT's own pretrained encoder, our reproduction of EPVT exceeded T4 |

### ISIC 2018, CPT's encoder, mean of five splits

| Label | Quantity | Value [95 % interval] |
|---|---|---|
| * | CPT | 0.623 [0.592, 0.653] |
| * | T4 with PanDerm-L | 0.689 [0.645, 0.731] |
| * | T4 | 0.661 [0.614, 0.707] |
| * | T3 | 0.394 [0.345, 0.444] |
| * | N0 | 0.419 [0.370, 0.471] |
| * | T4 − CPT | +0.038 [+0.006, +0.070] |
| * | T4 with PanDerm-L − T4 | +0.027 [-0.002, +0.058] |
| * | T4 − T3 | +0.267 [+0.228, +0.306] |
| * | T4 − N0 | +0.242 [+0.200, +0.283] |

### ISIC 2019, EPVT's encoder, bias 1, split 1

| Label | Quantity | Value [95 % interval] |
|---|---|---|
| * | EPVT | 0.696 [0.674, 0.718] |
| * | T4 with PanDerm-L | 0.726 [0.704, 0.748] |
| * | T4 | 0.657 [0.631, 0.681] |
| * | T3 | 0.510 [0.482, 0.537] |
| * | N0 | 0.514 [0.486, 0.542] |
| * | T4 − EPVT | -0.040 [-0.056, -0.024] |
| * | T4 with PanDerm-L − T4 | +0.070 [+0.054, +0.085] |
| * | T4 − T3 | +0.147 [+0.137, +0.158] |
| * | T4 − N0 | +0.142 [+0.131, +0.154] |

### ISIC 2019, only test images whose lesion is not in training

| Label | Quantity | Value [95 % interval] |
|---|---|---|
| * | EPVT | 0.614 [0.582, 0.645] |
| * | T4 with PanDerm-L | 0.672 [0.645, 0.699] |
| * | T4 | 0.603 [0.571, 0.635] |
| * | T3 | 0.444 [0.415, 0.472] |
| * | N0 | 0.446 [0.416, 0.477] |
| * | T4 − EPVT | -0.011 [-0.034, +0.013] |
| * | T4 with PanDerm-L − T4 | +0.069 [+0.048, +0.091] |
| * | T4 − T3 | +0.159 [+0.145, +0.173] |
| * | T4 − N0 | +0.157 [+0.140, +0.173] |

### ISIC 2018 per split

| Label | Split | CPT | T4, PanDerm-L | T4 | T3 | N0 | T4 − CPT | T4 − T3 |
|---|---|---|---|---|---|---|---|---|
| * | 1 | 0.627 | 0.685 | 0.670 | 0.394 | 0.421 | +0.043 [+0.001, +0.084] | +0.277 [+0.230, +0.322] |
| * | 2 | 0.652 | 0.689 | 0.666 | 0.428 | 0.454 | +0.014 [-0.030, +0.056] | +0.239 [+0.193, +0.285] |
| * | 3 | 0.620 | 0.674 | 0.661 | 0.385 | 0.409 | +0.041 [+0.004, +0.077] | +0.276 [+0.228, +0.323] |
| * | 4 | 0.575 | 0.708 | 0.662 | 0.379 | 0.410 | +0.087 [+0.047, +0.127] | +0.283 [+0.248, +0.319] |
| * | 5 | 0.641 | 0.688 | 0.648 | 0.384 | 0.403 | +0.006 [-0.033, +0.047] | +0.263 [+0.218, +0.310] |

T4 on B1k 0.657 [0.631, 0.681] beside the published 0.746 (unpaired): Not above the published value.

### Settings and decisions at 0.5

| Label | Benchmark | Split | Arm | C | λ | Validation AUROC | Test AUROC | Balanced accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|---|---|---|
| * | ISIC 2018 | 1 | T4 | 0.3 | 1 | 0.758 | 0.670 | 0.512 | 0.071 | 0.953 |
| * | ISIC 2018 | 1 | T3 | 30 | 0.01 | 0.495 | 0.394 | 0.452 | 0.167 | 0.738 |
| * | ISIC 2018 | 1 | N0 | 30 | 0 | 0.492 | 0.421 | 0.459 | 0.190 | 0.728 |
| * | ISIC 2018 | 2 | T4 | 0.3 | 1 | 0.668 | 0.666 | 0.513 | 0.097 | 0.929 |
| * | ISIC 2018 | 2 | T3 | 30 | 0.01 | 0.372 | 0.428 | 0.468 | 0.177 | 0.759 |
| * | ISIC 2018 | 2 | N0 | 30 | 0 | 0.364 | 0.454 | 0.463 | 0.177 | 0.749 |
| * | ISIC 2018 | 3 | T4 | 0.3 | 1 | 0.735 | 0.661 | 0.511 | 0.081 | 0.941 |
| * | ISIC 2018 | 3 | T3 | 30 | 0.01 | 0.472 | 0.385 | 0.442 | 0.154 | 0.729 |
| * | ISIC 2018 | 3 | N0 | 30 | 0 | 0.509 | 0.409 | 0.455 | 0.187 | 0.723 |
| * | ISIC 2018 | 4 | T4 | 1 | 1 | 0.630 | 0.662 | 0.529 | 0.148 | 0.910 |
| * | ISIC 2018 | 4 | T3 | 30 | 1 | 0.414 | 0.379 | 0.436 | 0.109 | 0.763 |
| * | ISIC 2018 | 4 | N0 | 30 | 0 | 0.452 | 0.410 | 0.441 | 0.172 | 0.710 |
| * | ISIC 2018 | 5 | T4 | 0.3 | 1 | 0.671 | 0.648 | 0.515 | 0.095 | 0.935 |
| * | ISIC 2018 | 5 | T3 | 30 | 0.01 | 0.412 | 0.384 | 0.437 | 0.159 | 0.715 |
| * | ISIC 2018 | 5 | N0 | 30 | 0 | 0.422 | 0.403 | 0.451 | 0.183 | 0.720 |
| * | ISIC 2019 | 1 | T4 | 30 | 0.1 | 0.922 | 0.657 | 0.586 | 0.363 | 0.808 |
| * | ISIC 2019 | 1 | T3 | 30 | 0.1 | 0.946 | 0.510 | 0.490 | 0.309 | 0.672 |
| * | ISIC 2019 | 1 | N0 | 3 | 0 | 0.945 | 0.514 | 0.500 | 0.321 | 0.680 |

## Checks
- `choices.json` was pushed (13ee004) and the remote copy verified before any score. Each benchmark was scored once: ISIC 2018 at 06:00:36 UTC, after CPT (A75) had been scored; ISIC 2019 at 06:06:45 UTC on 2026-12-23, after A77 was frozen.
- Both encoders equal independent implementations in the tests, and training images and labels equal T4's in A75 and A77. 210 fits, no failed candidate. T4 on ISIC 2018 chose the largest λ (1) in all splits and the smallest C (0.3) in four; the grid was not extended.
- No CPT, EPVT or PanDerm-L run was repeated. Statistics recomputed from the saved private predictions are identical, and so are the rebuilt tables.

## Deviations and notes
- **One technical repair after scoring.** The frozen script had saved and verified the statistics, but its table step looked for a 95 % row of T4 − CPT that is stored only as E1. The new `se_tables.py` calls the frozen function unchanged and gives it a copy of E1's row. No frozen
  file was edited and no number was recomputed.
- Cost: under US$0.10 (limit US$1). The fits ran while A77 kept the machine busy.
