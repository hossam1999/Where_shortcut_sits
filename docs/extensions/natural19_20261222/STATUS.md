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
- 2026-12-22 19:11 — **Timing at real size (12,000 originals, random data):** a T4 fit takes 35-103 s with 4 threads (0.35-0.4 s per iteration), 7.8 GB peak. **Forecast:** 50 fits per set, six sets, three side by side: about 2-2.5 h on the CPU beside A75.
  Cost: US$0.53 for the download, about US$0.2 for the 1.6 h of GPU time that A75 waits, and any time after A75 ends; about US$0.75-0.9 in all. Limit US$2, so the study goes on.
  **Resume:** `n19_prep.py clean | discs | check`, then `n19_run.py select <bias> <split>` for every set without a `select_*.json`.
- 2026-12-22 20:58 — **Step 2: features extracted and checked.** W features for 20,599 clean images and 17,159 images per disc position; every one of the 17,533 clean training/validation inputs equals its audited array. sha256:
  clean ceaa6560f23640c2fe2cfd192ffd02f5c948383c63b00203466864c744a9746e, inside 26b2e54bd17e5770f5399f0e090ece4c05a23d351f98aa4ef39630a9f32e9f91,
  outside c68046fe537f282d562dd373f66292d8b4f6712be36d9be927613334ef184048; clean inputs 840b753402428f63701f4080106aec12b8f06d7a574d5b91b6165f9553df447d. No fit on real labels and no score exists yet.
  A75's launcher was held between two of its runs from the end of its split-1 seed-0 run until 20:57:47 and then released; its next run started at once.
- 2026-12-22 21:08 — **Selection running (training and validation images only).** Started 20:58 with three sets side by side. With CPT's data loading that exceeded the 11.5-core quota, and CPT's epochs went from about 14.5 s to 18 s. **Order chosen: CPT first.**
  At 21:03 A77 went down to two sets at a time; the third fit process (set 1, split 3) was paused, not restarted, and resumes when one of the other two ends. CPT's epochs are then about 15.5-16 s. No A75 process was touched and no fit setting changed.
- 2026-12-22 22:35 — **Forecast corrected.** On the real features a fit with disc copies takes about 200-250 s, not 35-103 s: the solver needs more iterations than on random data. N0, N1, T1 and T2 are selected for splits 1 and 2 at bias 1, with no failed candidate; T3 is running.
  About 2.6 h per set, so all six sets end at about 05:00 UTC on 2026-12-23. Expected A77 spend about US$1.1-1.3 (limit US$2). Nothing in the fits is changed to save time; a third set runs beside the other two once A75's training has ended.
- 2026-12-23 06:05 — **Step 3: settings chosen on validation images only and frozen; nothing scored.** Six sets, 50 fits each, no failed candidate; 2.7-3.8 h per set of fitting while sharing the CPU (set 1, split 3 took 5.4 h with its pause).
  Validation AUROC (N0 / N1 / T1 / T2 / T3 / T4): split 1 0.960 / 0.944 / 0.960 / 0.946 / 0.964 / 0.950; split 2 0.959 / 0.936 / 0.959 / 0.933 / 0.961 / 0.938; split 3 0.963 / 0.943 / 0.963 / 0.940 / 0.968 / 0.946;
  split 4 0.970 / 0.954 / 0.971 / 0.953 / 0.972 / 0.956; split 5 0.963 / 0.941 / 0.961 / 0.938 / 0.964 / 0.943; bias 0.9 0.961 / 0.947 / 0.961 / 0.944 / 0.962 / 0.946. The validation sets carry the training bias. T3 and T4 chose C = 30, the end of the registered grid, in every set; the grid is not extended.
  **On the 22:35 entry:** the reason given there had not been measured. It has now: fits need a median of 200-380 solver iterations (at most 1,900), against roughly 90-280 implied by the timing on random data; sharing the CPU adds to that.
- 2026-12-23 06:15 — **Step 4: scored once, reported.** Remote `choices.json` verified (af40940); marker 2026-12-23 06:06:15 UTC; 233,406 private prediction rows, sha256 b7d9275a2bceb573db43ef191a2db4f5bc751ee3edd8a89caab991e0fe17b85b.
  Q1 0.030 [0.012, 0.048]: "T4 exceeded our reproduction of EPVT". Q2 0.149 [0.140, 0.160]: "Erasure improved discrimination under natural artifact reversal in a second benchmark". Against 0.746: not above the published value.
  **Repair after scoring:** the first statistics run crashed while writing (a NumPy integer, refused by the JSON writer); it printed and saved no value. `n19_stats.py` (with a test) calls the frozen functions and converts number types only. The frozen files are unchanged. Statistics and tables rebuilt from the saved predictions are identical.
