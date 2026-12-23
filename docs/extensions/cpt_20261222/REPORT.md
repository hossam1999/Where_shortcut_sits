# A75 — CPT (ICML 2024) re-implemented on the ISIC trap sets, against T4 (CPT-20261222-v1)

**Gate, split 5: passed.** Our CPT reaches a mean test AUROC of 0.641 over three seeds, 95 % interval [0.604, 0.677], against the published 0.649. The difference is 0.008; the limit was 0.05, and the stricter 0.03 is also met. *

**T4 exceeded our reproduction of CPT on identical images.** T4 − CPT, mean of five splits: 0.066, 95 % interval [0.034, 0.097] (0.689 against 0.623). *

## Always stated with this comparison
- **T4 uses a dermatology foundation model (PanDerm-L), seven artifact labels and lesion masks in training. CPT uses a general ImageNet-21k ViT-B/16 and one artifact label. The comparison is between complete methods and does not show which
  part of T4 matters.** Study A78 (registered separately) puts T4's training method on CPT's own encoder.
- T4's scores on these trap sets were known before this study, and the sets were used throughout T4's development. Every row is therefore marked "*"; this is not a confirmatory test. CPT's settings were fixed without using any test score of ours.
- "Our reproduction" is our own implementation from the paper and the registered description. The authors' code was not opened or downloaded on this machine.

## Reading the result
- **The lead is present in every split, but its size varies.** It runs from 0.037 to 0.133, and in split 2 the interval includes 0. Split 4 contributes most, because CPT is weakest there (0.575). Without split 4 the difference is 0.049 [0.016, 0.081].
- **T4 is not better at a fixed threshold of 0.5.** There CPT has the higher balanced accuracy (0.575 against 0.546; no interval was registered for this). T4 finds only 20 % of the melanomas at that threshold, with 89 % specificity. The result above is
  about ranking (AUROC), not about decisions at 0.5.
- **The variant that validation chose was not the better one at test.** Validation chose variant P (the paper's equations). On split 5 variant C (the authors' code as described in the protocol) scored slightly higher at test, 0.653 against 0.641, and
  both reproduce the published value. C was not trained on splits 1–4, as registered, so nothing is known about it there.
- **CPT's checkpoint choice is noisy.** Validation has 154 images. In 4 of the 15 variant-P runs the chosen checkpoint is from epoch 1, and seeds of the same split differ by up to 0.145 in test AUROC (split 4).
- Taking the best checkpoint within 50 epochs, or adding the random hue jitter at test, does not change the direction (0.078 and 0.061).
- **Split 5, descriptive and unpaired:** T4's committed 0.691 (0.688 in the refit used here) against the published 0.649.

## Tables
Intervals are 95 %, from 10,000 paired draws (seed 20261223) with one weight per unique image, shared across splits, seeds and methods. Splits and seeds are treated as fixed, so the intervals do not include the variation between training runs.

### Gate and primary contrast

| Label | Quantity | Estimate [95 % interval] | Result |
|---|---|---|---|
| * | CPT (variant P), split 5, mean of three seeds (published 0.649) | 0.641 [0.604, 0.677] | gate passed; stricter 0.03 limit passed |
| * | **T4 - CPT, five splits** | 0.066 [0.034, 0.097] | T4 exceeded our reproduction of CPT on identical images |

### AUROC per split

| Label | Split | CPT seed 0 | seed 1 | seed 2 | CPT mean | T4 | T4 − CPT |
|---|---|---|---|---|---|---|---|
| * | 1 | 0.620 | 0.653 | 0.609 | 0.627 [0.592, 0.661] | 0.685 [0.634, 0.734] | 0.057 [0.017, 0.097] |
| * | 2 | 0.621 | 0.675 | 0.660 | 0.652 [0.619, 0.684] | 0.689 [0.638, 0.737] | 0.037 [-0.005, 0.077] |
| * | 3 | 0.606 | 0.628 | 0.625 | 0.620 [0.569, 0.669] | 0.674 [0.624, 0.724] | 0.054 [0.013, 0.095] |
| * | 4 | 0.574 | 0.648 | 0.503 | 0.575 [0.535, 0.613] | 0.708 [0.663, 0.752] | 0.133 [0.090, 0.175] |
| * | 5 | 0.669 | 0.621 | 0.634 | 0.641 [0.604, 0.677] | 0.688 [0.641, 0.734] | 0.046 [0.007, 0.086] |
| * | Mean | | | | 0.623 [0.592, 0.653] | 0.689 [0.645, 0.731] | 0.066 [0.034, 0.097] |

### Leave one split out

| Label | Left out | T4 − CPT |
|---|---|---|
| * | 1 | 0.068 [0.035, 0.100] |
| * | 2 | 0.073 [0.040, 0.105] |
| * | 3 | 0.068 [0.035, 0.102] |
| * | 4 | 0.049 [0.016, 0.081] |
| * | 5 | 0.070 [0.037, 0.103] |

### Both variants on split 5 (mean of three seeds)

| Label | Variant | Validation AUROC, seeds 0 / 1 / 2 | Test AUROC, seeds 0 / 1 / 2 | Test mean | Best within 50 epochs | With hue jitter at test |
|---|---|---|---|---|---|---|
| * | P | 0.690 / 0.652 / 0.638 | 0.669 / 0.621 / 0.634 | 0.641 [0.604, 0.677] | 0.630 [0.595, 0.665] | 0.603 [0.567, 0.639] |
| * | C | 0.668 / 0.715 / 0.577 | 0.646 / 0.699 / 0.612 | 0.653 [0.616, 0.689] | 0.636 [0.600, 0.673] | 0.634 [0.598, 0.671] |

### CPT on five splits under the other two versions

| Label | Version | CPT | T4 − CPT |
|---|---|---|---|
| * | within 50 epochs | 0.611 [0.585, 0.637] | 0.078 [0.040, 0.114] |
| * | hue jitter | 0.628 [0.598, 0.657] | 0.061 [0.028, 0.093] |

### Decisions at 0.5 (mean of seeds, then splits)

| Label | Method | Balanced accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| * | CPT | 0.575 | 0.649 | 0.501 |
| * | T4 | 0.546 | 0.201 | 0.892 |

### Every run

| Label | Variant | Split | Seed | Best validation AUROC | At epoch | Test AUROC | No-solution steps | Missing-group steps | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| * | P | 1 | 0 | 0.681 | 77 | 0.620 | 2 | 0 | 46.9 |
| * | P | 1 | 1 | 0.718 | 89 | 0.653 | 2 | 0 | 26.4 |
| * | P | 1 | 2 | 0.752 | 1 | 0.609 | 5 | 0 | 25.3 |
| * | P | 2 | 0 | 0.632 | 87 | 0.621 | 2 | 0 | 25.3 |
| * | P | 2 | 1 | 0.735 | 7 | 0.675 | 2 | 0 | 26.0 |
| * | P | 2 | 2 | 0.680 | 1 | 0.660 | 8 | 0 | 26.0 |
| * | P | 3 | 0 | 0.669 | 87 | 0.606 | 1 | 0 | 25.6 |
| * | P | 3 | 1 | 0.689 | 100 | 0.628 | 4 | 0 | 26.1 |
| * | P | 3 | 2 | 0.580 | 93 | 0.625 | 6 | 0 | 26.4 |
| * | P | 4 | 0 | 0.587 | 68 | 0.574 | 4 | 0 | 26.2 |
| * | P | 4 | 1 | 0.613 | 32 | 0.648 | 1 | 0 | 25.7 |
| * | P | 4 | 2 | 0.608 | 1 | 0.503 | 7 | 0 | 25.9 |
| * | P | 5 | 0 | 0.690 | 1 | 0.669 | 2 | 0 | 24.8 |
| * | P | 5 | 1 | 0.652 | 5 | 0.621 | 2 | 0 | 24.3 |
| * | P | 5 | 2 | 0.638 | 75 | 0.634 | 2 | 0 | 24.4 |
| * | C | 5 | 0 | 0.668 | 1 | 0.646 | 0 | 1469 | 24.4 |
| * | C | 5 | 1 | 0.715 | 12 | 0.699 | 0 | 1431 | 24.3 |
| * | C | 5 | 2 | 0.577 | 80 | 0.612 | 0 | 1381 | 24.4 |

## Weight step and runtime
- Variant P: the programme had no solution in 50 of 171,000 steps (15 runs); no batch missed a group. Variant C: always solvable, but 4,281 of 34,200 steps (12.5 %) missed a group and used equal weights.
- About 25 minutes per run on an RTX 5060 Ti. Split 1, seed 0 took 47 minutes while it shared the GPU with another study's feature extraction. No run diverged, was repeated or was replaced.
- Validation curves of all 18 runs: `results/extensions/cpt_20261222/validation_curves.csv`.

## Checks
- `choices.json` was pushed (a1ac79d) and the remote copy verified before the start marker of 2026-12-23 01:50:43 UTC. All test sets were scored once. All 36 checkpoints reproduced their recorded validation AUROC before the freeze.
- **T4 is a refit**, as decided by the author, because no saved predictions existed. It passed the registered acceptance check before any CPT test score: largest split difference 0.0036 (limit 0.02), mean 0.6885 against 0.6903 (limit 0.01).
- Statistics recomputed from the saved private predictions are identical, and so are the rebuilt tables.

## Deviations and notes
- **No deviation from the protocol.** The details it leaves open were fixed in `STATUS.md` before training, mainly: TF32 single precision (group gradients within about 0.1 % of double precision), use of the last smaller batch, and the scaling of the matrix in the weight step.
- **Same images, different framing.** T4 sees the centre square of each photograph (P16's images); CPT sees the whole photograph resized, as registered. T4 also leaves out training images without a valid disc position (split 1: 1,770 of 1,822 kept).
- The published training file has 1,826 images; the public one has 1,822. This difference is unexplained.
- Cost: about US$1.3 from 15:45 to 01:57 UTC (limit US$3). The machine was also used by A76 and A77 in that time; only A77's download and A76's pause are left out.
