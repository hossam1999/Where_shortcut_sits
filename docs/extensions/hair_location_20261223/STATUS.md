# A79 status log
- 2026-12-23 — Registered. No feature, fit or score of this study exists.
- 2026-12-23 09:22 — Started; machine total then US$4.78 (US$0.1268/h, US$0.0533 per GB). Limit for this study US$2.
- 2026-12-23 10:00 — **Step 0 done (label use: strata, folds, counts only). No feature of this study has been used in a fit.**
  - Hair groups equal the registered counts exactly (free 3,551 / 817, inside 4,507 / 1,502, outside 2,264 / 293). 10,618 of the 12,934 images were here from A77; the other 2,316 were read one by one from the official ISIC archive (partial reads, 1.08 GB, size and CRC of every file checked). The hair-mask archive was not downloaded.
  - 6 images with an empty lesion mask are excluded (2 per group), leaving 12,928. 26 files are byte-identical copies of another; 8,521 lesion groups. 1,631 images have no lesion ID and are their own group.
  - **Support rule met in all five folds, no merging of size bins.** Melanomas with hair in training 155-170 (at least 60); reversed test sets 54-98 melanomas (at least 20) and 474-991 others (at least 60).
  - **Lesion size balance** (standardised difference, hair minus free): before 0.92 / 1.32 (inside, melanoma / other) and −1.09 / −0.74 (outside); after, in the main design, within ±0.08 in every set. The second design, balanced for source only, keeps most of the difference (0.6 to 1.0 inside, −1.3 to −1.1 outside in training), as expected.
  - Render and mask audit: 12,910 masked images and 4,320 new disc renders, no wrong pixel. A77's placements and clean arrays are reproduced for all 8,648 shared images.
  - Per-fold counts: `results/extensions/hair_location_20261223/counts.csv`; balance: `balance.csv`; images T4 leaves out: `t4_left_out.csv`.
- 2026-12-23 10:00 — **Step 1 done: code and 18 tests, before any fit on real labels.** Details the protocol leaves open, fixed now:
  1. Folds are stratified by the melanoma label. Lesion size is the area of this project's retrained U-Net mask (A74) on the 224 grid, for every image; the hair groups come from the committed table alone.
  2. Equal training sizes: the larger set of a fold is cut per label to the size of the smaller one; strata keep their shares and the hair rate stays at 90 / 10 up to one image per stratum.
  3. Second design: `build_trap_envs` is called unchanged on this study's folds. The validation set of fold k is that function's correlated set (90 / 10) of fold k + 1, the validation fold.
  4. "Without dark corners": the main design is rebuilt from images without an `mvig` row, same folds, all arms refitted (as the project's `exclude_vignetting` option does). It is small (about 23 melanomas per fold in the reversed hair-outside set) and descriptive.
  5. N0, N1, M0 and M1 use every image of a training or validation set. T4 leaves out images without a valid disc place in both.
  6. Part B: N0 and N1 use the same training and validation originals as the T4 refit of A75.
  - Time of all five arms on random data at 2,200 training images: 90 s per set. **Forecast:** 35 min GPU, 35 sets in 30-60 min on the CPU, then scoring and report; about 2.5-3 h and US$0.45-0.55 in all.
