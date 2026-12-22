# A77 status log
- 2026-12-22 — Registered. No feature, fit or score exists.
- 2026-12-22 18:56 — Started beside A75 (author's approval). A77's spend counts from here (machine total then US$2.40); time that A75 uses anyway is A75's.
- 2026-12-22 19:01 — **Step 0, data checks: all pass.** Trap sets at 54b20fbc. Split 1: 12,359 / 2,059 / 6,181 images, 1,123 test melanomas at bias 1; test 6,154 (1,120) at bias 0.9; IDs and labels equal the five saved EPVT seeds.
  No image is in two parts of any split. Archive: 25,335 files, 9,803,958,095 bytes, listing sha256 equal to `docs/DATA_MANIFEST.md`. The address in the machine prompt now only redirects to
  `isic-archive.s3.amazonaws.com/challenges/2019/`, the address already in the manifest, which was used. 20,599 images are used, 17,533 of them for training or validation in some split; the archive was deleted after extraction.
  | Set | Test images | Lesion also in training | No lesion ID | Training kept / removed | Validation kept / removed |
  |---|---|---|---|---|---|
  | bias 1, split 1 | 6,181 | 2,602 | 836 | 12,156 / 203 | 2,024 / 35 |
  | bias 1, split 2 | 6,181 | 2,584 | 836 | 12,156 / 203 | 2,009 / 50 |
  | bias 1, split 3 | 6,181 | 2,534 | 847 | 12,150 / 209 | 2,022 / 37 |
  | bias 1, split 4 | 6,181 | 2,600 | 838 | 12,143 / 216 | 2,021 / 38 |
  | bias 1, split 5 | 6,181 | 2,590 | 830 | 12,149 / 210 | 2,027 / 32 |
  | bias 0.9, split 1 | 6,154 | 2,675 | 829 | 12,170 / 212 | 2,022 / 41 |
  Removed = no valid disc place or an empty mask, for every arm alike (of 17,533: 6 empty masks, 121 without a place outside, 247 without a place inside the lesion).
  Unbiased check: 1,831 (bias 1) and 1,853 (bias 0.9) images of `test_bias_0_1` are in no training or validation file.
- 2026-12-22 19:09 — Masks (U-Net of A74), placements and render audit done: 34,318 renders, 0 pixels changed outside the disc. sha256: masks 30751180b00e8fab2cf837863cde0dd1fa9fa258ea254774acb1e8fed3918933,
  placements 25a5e0bf16397e80bfa83b2edd7b425f39fae8d6fd219f0bfcc9131553de92f7.
- 2026-12-22 19:12 — **Step 1: code and 22 tests** (synthetic data; no feature-based fit on real labels yet). They cover every item of the machine prompt; the bootstrap equals `wtss.stats_crossed` (P6's estimator) with the lesion group in place of the image.
  **Details the protocol leaves open, fixed now:** (1) one Poisson(1) weight per lesion group and draw, as in P6; Q1 also resamples the five seeds. (2) N0 and N1 are `PairHead` without the pair term; N1 uses the same erasure function as T2 and T4 (`leace_dxd`) on the clean rows.
  (3) The chosen classifiers are saved privately as arrays, hashed in `choices.json`, and applied once at scoring instead of being refitted. (4) "Lesion not in training" compares lesion IDs with the released training file; images without a lesion ID are kept in that subset.
  (5) Subset and artifact-group rows are means over splits 1-5 at bias 1.
  **GPU order:** A77's features run beside the CPT run in progress; the start of A75's next run is held until they are done. No A75 run is stopped or changed.
