# v13 — DermFM-Zero-Open whole image + v8 local detail + lesion-to-skin contrast (registration)

Registered 2026-12-16 (UTC time in the commit; A72 amendment 10). It follows the author's research brief "V13 proposal |
DermFM-Zero-Open with lesion-to-skin contrast" (16 December 2026, reference snapshot 7b2f1f6). The author authorised the run by
accepting the DermFM-Zero access agreement on their own Hugging Face account and asking for v13.

## 0. What has been seen before registration (disclosure)

- Seen: every v8 / v8L, v9 (T1–T3, T5) and v11 (T1–T5) test score; the four E7 DermLIP gates; E6 and E1. v11 and v9 both failed
  at T3 (PAD).
- Not seen: any v10 or v12 test score. v10 was frozen at 14:31 UTC and is scoring. v12 has a T1–T5 `.done` marker, but I have not
  read its results.
- Not seen: any DermFM-Zero-Open output on any test row. Until this registration is pushed, the only DermFM-Zero computations are
  on training images (the parity check in §2) and the label-free feature extraction for all rows. No classifier has been fitted on
  DermFM-Zero features.
- **This is adaptive benchmark evidence.** v13 was designed after v8–v11 had been scored on the same HAM and PAD test sets. Each
  version's Holm correction leaves the selection across versions unresolved. Any untouched cohort is reserved for a locked final
  comparison.

## 1. Questions (kept separate)

1. **Primary.** Does A beat both reproduced DermLIP linear probes (ViT-B/16 and PanDerm-B, their code; E7 gates all reproduced) in
   top-1 accuracy on HAM (T2, 1,503 test images) and on PAD (T3, 461)?
2. **Attribution (secondary family).** Does A beat the reproduced DermFM-Zero-Open probe, and the independently tuned G+L, on each
   dataset? A gain over DermLIP alone shows neither the value of the new encoder nor the value of R.
3. **Location.** Does any gain survive an artefact inside the lesion? This is run only if question 1 succeeds (§7).

## 2. Inputs, pinned

- **Code:** SiyuanYan1/DermFM-Zero at c9f3d6a149ab048ae8a98ea4701e23b271e7368a (clean checkout, `/workspace/third_party/DermFM-Zero`).
- **Isolation:** the bundled `src/open_clip` fork runs in the shared venv, made isolated by import path: `PYTHONPATH=src:linear_probe`,
  with the run asserting that `open_clip.__file__` lies under `third_party/DermFM-Zero/`. No separate venv; package versions are
  recorded in `results/v13/frozen.json`.
- **Weights:** HF `redlessone/DermFM-Zero` revision 0bad5bb3b090327cf3868425f6582551255f68f5.
  - `open_clip_pytorch_model.bin` sha256 `83f498e3ee5e0963a14356b2d0facde640a2f108972d12437705a805f30d2918`.
  - `open_clip_config.json` sha256 `8dc39de2b8c4877089b5a58be0a6ca6048f489c3a2f44aef89890e9338d75f07`.
  - Obtained over the author's SSH key after the author accepted the agreement. The weights are not in git.
- **Manifests:** sha256 verified on 2026-12-16 and identical to the thesis log.
  - `HAM-official-7-lp/meta.csv` (8,012 / 500 / 1,503): `c68a878c…77c35`.
  - `pad-lp/meta.csv` (1,493 / 344 / 461): `dc636c19…159d`.
- **Parity check** (64 training images per dataset; `/workspace/data/v13/check.json`):
  - The single-pass extractor's pooled G equals the official `extract_features_from_dataloader` output to max |Δ| 6.7e-6 (HAM) and
    4.3e-6 (PAD). The difference is batch padding; the path is fp32 in both.
  - Labels match, the 64 files are unique per dataset, and the 196 × 1024 tokens are finite.
  - `encode_image` equals the wrapper's pooled output exactly (|Δ| = 0), so enabling the token read-out leaves G unchanged.
  - Token order: altering only the top-right 16 × 16 pixel block changes only patch token 13 at the patch embedding, i.e. row-major.
- **Pixels:** all primary features use the E7 images.
  - HAM E7 files are byte-identical to the ISIC HAM10000 files (10,015 / 10,015, v11 check).
  - PAD E7 files are the 400 × 400 PNGs. v13 does **not** reuse v8's PAD local cache, which was extracted on the P27 JPEG copies.

## 3. Blocks

- **G (whole image).** `get_encoder("open_clip_hf-hub:redlessone/DermFM-Zero")` from the pinned builder, with `linear_prob=True`
  (asserted `visual.use_prehead_features`).
  - `model.encode_image`: 1,024-d pre-head pooled feature, fp32.
  - Their eval transform: Resize 256 (short edge, bilinear), CenterCrop 224, mean = SD = 0.5.
- **L (local detail).** v8's frozen V2 | pd+dl block, 7,168-d: [PanDerm-L masked 2048 | PanDerm-L ring 2048 | DermLIP PanDerm-B
  masked 1536 | ring 1536].
  - Same v8 code: `v8feats.run`, D4 average, v7 pooling. No logit adjustment, no erasure, and no v8 test scoring is called.
  - HAM: the v8 cache (`e6_v7.npy` + `ham_dl_*`) on manual masks (Tschandl HAM10000 segmentations; empty mask → whole frame, as in
    v8). The cache stores no per-row hashes, so v13 records instead: the key order, and the sha256 of the inputs and of the mask files
    (`input_hashes.json`).
  - PAD: **re-extracted on E7 pixels** (`v8feats.run`, tag `pad_e7`). Masks come from the shared lesion U-Net (ResNet-34 at 384,
    trained on HAM + ISIC 2018 masks; held-out Dice 0.94), predicted on the E7 pixels by the P27 procedure line for line: 224 input,
    horizontal-flip average, > 0.5, largest component. 2,298 masks, 0 empty, mean area 0.344.
- **R (lesion-to-adjacent-skin contrast)** from the patch tokens of G's own forward pass (`scripts/replication/v13/contrast.py`):
  1. Bring the binary mask to native resolution, then apply G's geometry with nearest-neighbour interpolation (Resize 256, CenterCrop
     224). Average 16 × 16 cells into 14 × 14 coverage, row-major.
  2. Lesion cells have coverage ≥ 0.75. Reference cells have coverage ≤ 0.05 and lie within a two-cell square (Chebyshev) dilation of
     the lesion cells.
  3. L2-normalise each token (floor 1e-12). R = coordinate-wise median of the lesion tokens minus that of the reference tokens; for
     even counts the median is the midpoint (linear quantile).
  4. **Invalid** when either region has fewer than 4 cells or the mask is a fallback. Invalid R is set to 0 **after** the head's
     normalisation, and the image is kept. R is unevaluable on a split with no valid training R; a fallback to G+L is never counted
     as support for R. Coverage is reported by dataset, class and mask source.
  5. The reference region is "adjacent", not "healthy": hair, borders and other objects can fall in it. Training overlays are
     reviewed and described, but nothing is changed in response.
  6. **Shuffled control:** the same cells, with token positions permuted by a deterministic, label-free permutation per image
     (`default_rng([20261215, crc32(key)])`). The shuffled R (Rs) is computed in the same pass, for training and test alike.

## 4. Head (one classifier per task; no metadata; no prediction averaging)

- **Normalisation** (v11 BlockProbe, subclassed): each block is standardised by training-row means and population SDs (SD floor 1e-6)
  and then L2-normalised per image (floor 1e-12). R's statistics come from valid training rows only.
- **Features:** x = [G, α·L, 0.25·R], 9,216-d.
- **Objective:** softmax cross-entropy summed over rows, plus ‖W‖²/(2C), with an unpenalised intercept and zero initialisation.
  Solved with v11's deterministic L-BFGS-B (float64, GPU objective, maxiter 500, ftol 1e-10, one 4× retry on an iteration stop).
- **Selection** on each task's designated validation rows only:
  - α ∈ {0.25, 0.5, 1, 2} and C ∈ {0.1, 1, 10, 100}.
  - Criterion: accuracy (T2 / T3), W-F1 (T1 / T4 / T5), and training-environment AUROC (E2 / E5).
  - Exact ties go to the smaller α, then the smaller C (α ascending outer loop, C ascending inner loop, strict >).
  - Every candidate is logged. Refits use training rows only. There are no test-driven changes, class overrides or metadata.

## 5. Arms and controls (all on the same rows; none may replace A after scoring)

| Arm | Definition |
|---|---|
| **A** | [G, α L, 0.25 R], α and C selected — **only primary candidate** |
| Open probe | Official DermFM-Zero LP, their `linear_eval.py` unchanged (HAM, PAD, `--percent_data 1.0`); reference row |
| G | [G], C selected |
| L | [L], C selected |
| G+L tuned | [G, α L], α and C selected on the same grid — strongest direct control for R |
| G+L @A | [G, α L] at A's selected α and C, R omitted |
| G+R | [G, 0.25 R], C selected |
| A-shuffled | [G, α L, 0.25 Rs] at A's α and C (shuffled train and test) |

**Open probe (reference reproduction).**
- Pinned launcher logic restricted to HAM and PAD at 100 %: `python linear_probe/linear_eval.py --batch_size 256 --model
  open_clip_hf-hub:redlessone/DermFM-Zero --csv_path … --image_key image_path --percent_data 1.0`, from the repository root, with
  separate output directories.
- Deviations: `CUDA_VISIBLE_DEVICES=0` (the only GPU; the launcher hardcodes 1) and `--num_workers 3` (thread limit; engineering
  only).
- Their solver as released: `valid_feats=None`, cost = feature dim × classes / 100.
- **Gate:** reproduced if |their-code accuracy − Table 7 (100 %)| ≤ 0.05 (the E7 rule). Table 7 gives HAM 0.8955 and PAD 0.8026.
  Differences are recorded in counts and points. A mismatch is investigated through input and implementation checks only, never by
  tuning against test accuracy.

## 6. Order of work, scoring and decisions

1. Push this registration.
2. Score the Open probe first, behind a one-time marker `results/v13/scored/open.started`.
3. `select`: fit every candidate on training rows and evaluate on validation rows only; no test row enters any fit or prediction.
   Write `results/v13/frozen.json`, containing:
   - every choice, the candidate log and the code sha256s;
   - the weight hash and this registration's commit;
   - the T2/T3 coverage report.
   Push.
4. `score` (marker `results/v13/scored/T2T3.started` before any test prediction): predictions are saved, then analysed.
   - **Primary:** Holm over A's four comparisons (T2 / T3 × ViT-B/16 / PanDerm-B, all gates reproduced) with paired 10,000-draw
     bootstrap, seed 20261215, shared draws, and lesion clusters (HAM) / patient clusters (PAD).
     - **v13 succeeds** only if every one of the four has diff > 0 and Holm p < 0.05.
     - Output `V13_SUCCESS` or `V13_NOT_ALL_BEATEN`.
   - **Attribution family:** A vs the Open probe and A vs G+L tuned, on HAM and on PAD, with its own Holm over 4. Comparisons
     against an unreproduced Open gate are descriptive.
   - **Reported:** all other arms vs both DermLIP probes, effect sizes and 95 % CIs. Also: paired correct-only counts, confusion
     matrices, per-class recall, balanced accuracy, macro-F1 and calibration (ECE, 15 bins; Brier).
5. **Secondary (after step 4; reported, never selection-relevant):**
   - **(a) PAD patient-disjoint assessment.**
     - Over all 2,298 E7 PAD images: `StratifiedGroupKFold(5, shuffle=True, random_state=0)` by patient (`PAT_<id>`), fixed now and
       never chosen by performance. Fold k is held out once; validation is fold (k+1) mod 5; training is the other three.
     - All methods are refit on identical grouped splits: A (same grid and selection), G+L tuned, and the three official probes
       (DermLIP ViT-B/16, DermLIP PanDerm-B, DermFM-Zero-Open; their code, per-fold CSVs).
     - Pooled out-of-fold accuracy is compared by paired bootstrap with patient clusters. A vs each probe is reported, with its own
       Holm over 4 (ViT-B/16, PanDerm-B, Open, G+L).
     - Class support and exact (file sha256) and near duplicates (G cosine ≥ 0.98 across different patients) are audited.
     - This is an internal assessment, not an independent external cohort.
   - **(b) Overlap sensitivity.** The released `data_deduplication` flags are matched to the LP test IDs. If any match, the scores are
     reported again with those images excluded from every arm. A missing flag is not evidence of a clean split.
   - **(c) T1 / T4 / T5, A only.**
     - T1 (descriptive; the PanDerm gate is unreproduced): HAM_clean, E6 split, W-F1 vs PanDerm's probe.
     - T4: the five HAM re-splits, vs R0.
     - T5: the five BCN folds, vs R0 (E1).
     - BCN20000 is listed in DermFM-Zero's pretraining data, so T5 is supporting evidence only, with exposure disclosed.
6. **Location** (E5 PAD matched inside / outside reversal; E2 BCN protocol): run only if the primary succeeds and the author's rules
   allow it.
   - Training-environment AUROC selection only; A vs the refitted PanDerm baseline, G and G+L tuned.
   - Report clean, aligned, inside-reversed and outside-reversed AUROC, and the change in the inside-vs-outside drop.
   - Otherwise location is marked **unrun**, with no mitigation claim.
7. **Stop rules.**
   - A failing step stops that line; no dead-end run is kept going (author).
   - Not run: a predicted-mask HAM sensitivity (the U-Net was trained on HAM masks, so its HAM predictions are not a clean "no manual
     annotation" condition).
   - Not run: the brief's separate HAM training-overlay review beyond descriptive figures.
   - Budget: the cumulative US$20 cap (US$4.7 spent at registration). A single time and cost line is logged in STATUS.

## 7. Interpretation rules (fixed now)

- If the Open probe alone explains the improvement, report that.
- If G+L tuned matches A, report no evidence for R.
- If A-shuffled matches A, report no evidence that location within the image matters for R.
- If only the patient-disjoint assessment improves, scope the claim to that setting.
- If A improves classification while worsening inside-ROI robustness, report the trade-off.
- Every failed version stays in the record.
