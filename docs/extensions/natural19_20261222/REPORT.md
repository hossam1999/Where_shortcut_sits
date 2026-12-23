# A77 — T4 and the value of erasure on natural artifacts, ISIC 2019 trap sets (NAT19-20261222-v1)

**Q1: T4 exceeded our reproduction of EPVT.** Bias 1, split 1: T4 − EPVT = 0.030, 97.5 % interval [0.012, 0.048] (AUROC 0.726 against 0.696). *

**Q2: Erasure improved discrimination under natural artifact reversal in a second benchmark.** Bias 1, mean of splits 1–5: T4 − T3 = 0.149, 97.5 % interval [0.140, 0.160] (0.724 against 0.575). It is positive in every split: 0.138, 0.140, 0.196, 0.132, 0.142. *

**T4 is not above the published EPVT value**: 0.726 on split 1 against 0.746 (unpaired; read from a figure, ±0.005). Our EPVT reproduction is itself 0.050 below that value.

## Reading the result
- **The disc copies add nothing here.** T4 − N1 = −0.001 [−0.006, 0.003]: erasing the artifact labels from clean images alone (N1) does as well as all of T4. The gain comes from erasure, not from the disc views or the consistency term.
- **The gain appears with every form of the comparison:** T2 − T1 = 0.142 and N1 − N0 = 0.155. At bias 0.9, T4 − T3 is 0.110.
- **Two earlier models of this project score higher on the same split** (saved values, no paired interval): v7L 0.779 and vF-img-PD 0.743 at bias 1; 0.818 and 0.804 at bias 0.9, against T4's 0.726 and 0.794. T4 is not the project's best model on this benchmark.
- **On test images whose lesion is not in training, every value is lower,** but the erasure gain stays: T4 0.660, T3 0.509, difference 0.150 [0.140, 0.161]. In each split, 41 to 43 % of the released test images show a lesion that is also in training.
- **Where no artifact is present, erasure hardly matters:** +0.011 [0.002, 0.021]. This is what one expects if it removes the shortcut rather than adding general skill.
- **On the unbiased test set** T4 is above EPVT when trained at bias 1 (0.051 [0.024, 0.078]); at bias 0.9 they are not separated (0.017 [−0.008, 0.043]).
- **Validation cannot show the benefit.** It carries the training bias, and there the arms without erasure look better (0.959 to 0.972, against 0.933 to 0.956 with erasure). Someone choosing between arms on such a validation set would not choose erasure.

## Always stated with these results
- **T4 uses a dermatology foundation model; EPVT uses an ImageNet ViT-B/16. Q1 compares complete methods, not their parts.** Q2 and the N rows compare parts on the same features. Study A78 (registered separately) puts T4's training method on EPVT's pretrained encoder.
- The artifacts are real, but the trap sets choose images so that artifacts and diagnosis are strongly linked. This is a stress test, not clinical prevalence.
- PanDerm's stated public pretraining sources do not name ISIC 2019; its in-house sources cannot be checked.
- PanDerm's crop can remove marks at the image border, such as dark corners, before the classifier sees them. EPVT resizes the whole image.
- The benchmark had been used in this project, and it shares images with the ISIC 2018 trap sets (770 of their 975 test images are in the bias-1 test set here, 727 in the bias-0.9 one). It is not an independent confirmation, and every row is marked "*".
- The artifact labels are probabilities inferred by a classifier (above 0.6), not hand labels.

## Tables
Intervals come from 10,000 draws (seed 20261224) with one weight per lesion group; for EPVT the five seeds are resampled too. In two descriptive rows many draws had no melanoma or no benign image, so their intervals rest on fewer draws and should not be relied on:
gel_border (8,657 valid; 3 to 6 melanomas per split) and ink (3,987 valid; 1 melanoma per split). Every other row has at least 9,900.

### Primary contrasts

| Label | Contrast | Estimate [97.5 % interval] | Image-level version [97.5 %] | Result |
|---|---|---|---|---|
| * | **Q1: T4 - EPVT, bias 1, split 1** | 0.030 [0.012, 0.048] | 0.030 [0.015, 0.045] | T4 exceeded our reproduction of EPVT |
| * | **Q2: T4 - T3, bias 1, mean of splits 1-5** | 0.149 [0.140, 0.160] | 0.149 [0.142, 0.157] | Erasure improved discrimination under natural artifact reversal in a second benchmark |

T4 at bias 1, split 1: 0.726 [0.704, 0.748] (95 %) beside the published 0.746 (read from Fig. 3a, ±0.005), unpaired: not above the published value.

### AUROC of every arm [95 % interval]

| Label | Test set | N0 | N1 | T1 | T2 | T3 | T4 | EPVT (5 saved seeds) |
|---|---|---|---|---|---|---|---|---|
| * | bias 1, split 1 | 0.570 [0.544, 0.596] | 0.726 [0.705, 0.747] | 0.589 [0.564, 0.614] | 0.725 [0.703, 0.747] | 0.589 [0.564, 0.614] | 0.726 [0.705, 0.748] | 0.696 [0.673, 0.718] |
| * | bias 1, split 2 | 0.594 [0.569, 0.619] | 0.723 [0.702, 0.745] | 0.590 [0.565, 0.615] | 0.726 [0.703, 0.747] | 0.589 [0.564, 0.613] | 0.729 [0.706, 0.750] | – |
| * | bias 1, split 3 | 0.542 [0.515, 0.568] | 0.731 [0.708, 0.753] | 0.562 [0.535, 0.587] | 0.730 [0.707, 0.752] | 0.534 [0.507, 0.560] | 0.730 [0.706, 0.752] | – |
| * | bias 1, split 4 | 0.577 [0.552, 0.602] | 0.712 [0.689, 0.735] | 0.572 [0.547, 0.596] | 0.707 [0.685, 0.729] | 0.573 [0.548, 0.598] | 0.705 [0.683, 0.727] | – |
| * | bias 1, split 5 | 0.568 [0.542, 0.594] | 0.735 [0.712, 0.756] | 0.595 [0.569, 0.620] | 0.731 [0.708, 0.752] | 0.590 [0.564, 0.614] | 0.732 [0.709, 0.753] | – |
| * | **bias 1, mean of splits 1-5** | 0.570 [0.546, 0.594] | 0.726 [0.705, 0.745] | 0.581 [0.557, 0.605] | 0.724 [0.703, 0.743] | 0.575 [0.551, 0.598] | 0.724 [0.703, 0.744] | – |
| * | bias 0.9, split 1 | 0.681 [0.657, 0.705] | 0.789 [0.770, 0.808] | 0.702 [0.679, 0.724] | 0.794 [0.775, 0.813] | 0.684 [0.661, 0.708] | 0.794 [0.774, 0.813] | 0.775 [0.753, 0.797] |

### Differences between arms [95 % interval]

| Label | Contrast | Split 1 | Split 2 | Split 3 | Split 4 | Split 5 | Mean of splits 1-5 | Bias 0.9, split 1 |
|---|---|---|---|---|---|---|---|---|
| * | T4 − T3 | 0.138 [0.128, 0.147] | 0.140 [0.131, 0.149] | 0.196 [0.184, 0.207] | 0.132 [0.124, 0.140] | 0.142 [0.133, 0.151] | 0.149 [0.141, 0.158] | 0.110 [0.101, 0.119] |
| * | T2 − T1 | 0.136 [0.126, 0.146] | 0.136 [0.126, 0.146] | 0.169 [0.157, 0.180] | 0.135 [0.126, 0.145] | 0.136 [0.127, 0.146] | 0.142 [0.133, 0.151] | 0.093 [0.084, 0.101] |
| * | N1 − N0 | 0.156 [0.145, 0.167] | 0.129 [0.120, 0.138] | 0.189 [0.177, 0.202] | 0.135 [0.127, 0.144] | 0.166 [0.156, 0.178] | 0.155 [0.146, 0.165] | 0.108 [0.098, 0.118] |
| * | T4 − N0 | 0.156 [0.145, 0.168] | 0.134 [0.124, 0.145] | 0.188 [0.175, 0.201] | 0.128 [0.119, 0.137] | 0.163 [0.152, 0.175] | 0.154 [0.144, 0.164] | 0.112 [0.102, 0.123] |
| * | T4 − N1 | 0.000 [-0.005, 0.006] | 0.005 [-0.000, 0.011] | -0.001 [-0.009, 0.007] | -0.007 [-0.012, -0.003] | -0.003 [-0.008, 0.001] | -0.001 [-0.006, 0.003] | 0.004 [-0.000, 0.009] |
| * | T4 − EPVT | 0.030 [0.014, 0.046] | – | – | – | – | – | 0.019 [0.001, 0.037] |

### Earlier models on split 1 (saved values, not recomputed)

| Label | Model | Bias 1 | Bias 0.9 | File |
|---|---|---|---|---|
| * | vF-img-PD (PanDerm-L, erases artifact labels) | 0.743 | 0.804 | `results/final/complete_rows/epvt.csv` |
| * | v7L | 0.779 | 0.818 | `results/replication/epvt/arms/v7l_comparison.csv` |
| * | ERM (five seeds) | 0.668 | 0.762 | `results/replication/epvt/arms/comparison_bias1_0.9.md` |

### Subsets of the bias-1 test sets (mean of splits 1-5) [95 % interval]

| Label | Subset | Images per split | Melanomas per split | T4 | T3 | T4 − T3 |
|---|---|---|---|---|---|---|
| * | test images outside the ISIC 2018 Task 1/2 images | 4981/4986/4975/4975/4982 | 1007/999/998/996/1000 | 0.758 [0.735, 0.779] | 0.605 [0.578, 0.631] | 0.153 [0.143, 0.163] |
| * | test images whose lesion is not in training | 3579/3597/3647/3581/3591 | 533/513/510/516/520 | 0.660 [0.637, 0.682] | 0.509 [0.485, 0.533] | 0.150 [0.140, 0.161] |
| * | test images with dark_corner | 3453/3448/3446/3439/3448 | 87/86/83/83/86 | 0.683 [0.613, 0.749] | 0.557 [0.483, 0.629] | 0.126 [0.104, 0.149] |
| * | test images with hair | 2055/2049/2060/2057/2051 | 760/756/763/762/756 | 0.768 [0.743, 0.791] | 0.615 [0.585, 0.645] | 0.153 [0.140, 0.167] |
| * | test images with gel_border | 629/626/625/629/623 | 5/4/3/6/3 | 0.714 [0.648, 0.832] | 0.564 [0.466, 0.744] | 0.151 [0.092, 0.192] |
| * | test images with gel_bubble | 1877/1865/1890/1883/1883 | 250/249/253/253/252 | 0.796 [0.769, 0.822] | 0.686 [0.654, 0.718] | 0.110 [0.097, 0.122] |
| * | test images with ruler | 2723/2725/2723/2707/2715 | 28/28/30/26/25 | 0.642 [0.567, 0.715] | 0.478 [0.392, 0.563] | 0.164 [0.133, 0.198] |
| * | test images with ink | 395/395/395/395/396 | 1/1/1/1/1 | 0.676 [0.638, 0.712] | 0.534 [0.495, 0.572] | 0.142 [0.117, 0.168] |
| * | test images with patches | 119/120/120/119/119 | 0/0/0/0/0 | undefined | undefined | undefined |
| * | test images with vasc | 837/843/857/836/837 | 205/196/198/208/201 | 0.709 [0.663, 0.751] | 0.556 [0.506, 0.606] | 0.152 [0.135, 0.170] |
| * | test images without any of the eight artifacts | 517/556/522/540/523 | 261/273/271/267/266 | 0.866 [0.837, 0.895] | 0.855 [0.824, 0.885] | 0.011 [0.002, 0.021] |

### Unbiased check: `test_bias_0_1`, images in no training or validation file of that bias [95 % interval]

| Label | Trained at | Images (melanomas) | T4 | T3 | N0 | EPVT | T4 − EPVT |
|---|---|---|---|---|---|---|---|
| * | bias 1 | 1831 (319) | 0.732 [0.699, 0.763] | 0.595 [0.558, 0.632] | 0.572 [0.534, 0.609] | 0.681 [0.647, 0.714] | 0.051 [0.024, 0.078] |
| * | bias 0.9 | 1853 (331) | 0.788 [0.757, 0.817] | 0.681 [0.644, 0.717] | 0.679 [0.642, 0.714] | 0.770 [0.739, 0.800] | 0.017 [-0.008, 0.043] |

### Decisions at 0.5

| Label | Arm | Bias 1 (mean of splits): balanced accuracy | sensitivity | specificity | Bias 0.9: balanced accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|
| * | N0 | 0.530 | 0.371 | 0.689 | 0.611 | 0.427 | 0.795 |
| * | N1 | 0.637 | 0.476 | 0.798 | 0.682 | 0.503 | 0.862 |
| * | T1 | 0.538 | 0.388 | 0.688 | 0.626 | 0.453 | 0.799 |
| * | T2 | 0.638 | 0.485 | 0.791 | 0.688 | 0.509 | 0.866 |
| * | T3 | 0.529 | 0.374 | 0.685 | 0.614 | 0.428 | 0.800 |
| * | T4 | 0.629 | 0.446 | 0.813 | 0.676 | 0.473 | 0.879 |

### Chosen settings (validation data only)

| Label | Set | N0 | N1 | T1 | T2 | T3 | T4 |
|---|---|---|---|---|---|---|---|
| * | bias1_split1 | C 3.0; val 0.960 | C 30.0; val 0.944 | C 10.0; val 0.960 | C 30.0; val 0.946 | C 30.0, λ 0.1; val 0.964 | C 30.0, λ 0.1; val 0.950 |
| * | bias1_split2 | C 10.0; val 0.959 | C 30.0; val 0.936 | C 10.0; val 0.959 | C 30.0; val 0.933 | C 30.0, λ 0.1; val 0.961 | C 30.0, λ 0.1; val 0.938 |
| * | bias1_split3 | C 1.0; val 0.963 | C 10.0; val 0.943 | C 3.0; val 0.963 | C 10.0; val 0.940 | C 30.0, λ 1.0; val 0.968 | C 30.0, λ 1.0; val 0.946 |
| * | bias1_split4 | C 10.0; val 0.970 | C 10.0; val 0.954 | C 10.0; val 0.971 | C 30.0; val 0.953 | C 30.0, λ 0.1; val 0.972 | C 30.0, λ 0.1; val 0.956 |
| * | bias1_split5 | C 3.0; val 0.963 | C 10.0; val 0.941 | C 10.0; val 0.961 | C 30.0; val 0.938 | C 30.0, λ 0.1; val 0.964 | C 30.0, λ 0.1; val 0.943 |
| * | bias0.9_split1 | C 10.0; val 0.961 | C 30.0; val 0.947 | C 30.0; val 0.961 | C 30.0; val 0.944 | C 30.0, λ 0.1; val 0.962 | C 30.0, λ 0.1; val 0.946 |

### Images

| Label | Set | Training (melanomas): released → used | Validation: released → used | Test (melanomas) | Test images whose lesion is in training | Test images without a lesion ID |
|---|---|---|---|---|---|---|
| * | bias1_split1 | 12,359 (2,250) → 12,156 (2,189) | 2,059 → 2,024 | 6,181 (1,123) | 2,602 | 836 |
| * | bias1_split2 | 12,359 (2,251) → 12,156 (2,183) | 2,059 → 2,009 | 6,181 (1,123) | 2,584 | 836 |
| * | bias1_split3 | 12,359 (2,243) → 12,150 (2,180) | 2,059 → 2,022 | 6,181 (1,123) | 2,534 | 847 |
| * | bias1_split4 | 12,359 (2,234) → 12,143 (2,167) | 2,059 → 2,021 | 6,181 (1,123) | 2,600 | 838 |
| * | bias1_split5 | 12,359 (2,251) → 12,149 (2,182) | 2,059 → 2,027 | 6,181 (1,123) | 2,590 | 830 |
| * | bias0.9_split1 | 12,382 (2,250) → 12,170 (2,189) | 2,063 → 2,022 | 6,154 (1,120) | 2,675 | 829 |

## Checks
- `choices.json` was pushed (af40940) and the remote copy verified before the start marker of 2026-12-23 06:06:15 UTC. Every test set was scored once.
- 300 fits, no failed candidate. T3 and T4 chose C = 30, the end of the registered grid, in all six sets; the grid was not extended.
- Test IDs and labels of split 1 equal those of the five saved EPVT seeds. EPVT, ERM, v7L and vF-img-PD were read from committed files; nothing was recomputed.
- Statistics recomputed from the saved private predictions are identical, and so are the rebuilt tables.

## Deviations and notes
- **One technical repair after scoring, before any statistic was seen.** The frozen script computed the statistics but could not write them, because the JSON writer refuses NumPy integers. The new `n19_stats.py` calls the frozen functions unchanged and only
  converts number types. No frozen file was edited, no prediction was recomputed, and the crash printed no value.
- Training and validation images without a valid disc position, or with an empty mask, were left out of every arm (203 to 216 of about 12,360 training images). No test image was left out.
- Cost: about US$1.3 (limit US$2): US$0.53 for the image download, the rest machine time that A75 did not use.
