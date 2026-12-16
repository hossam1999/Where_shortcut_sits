# Pre-registration: v11 — whole-image DermLIP ViT-B/16 block + v8 local block, one fused linear head

Registered 2026-12-16 (~13:40 UTC) on the P1 machine, from the author's design brief (`V11_AGENT_PROMPT.md` + prototype
`v11_probe.py`, supplied by the author; kept outside Git), **before any v11 fit**. Amendment line: A72 amendment 9 in
`docs/PREREGISTRATION_REPLICATION.md`. Run in parallel with v10 and v12 under A72 am. 8 (the author lifted the brief's "only after v10
fails" condition: "anything can be run in parallel … don't wait for anything to finish").

## What was known when v11 was designed (disclosure, repeated in every v11 report)

Seen: v8 / v8L T1–T5 and location tests; v9 T1–T3 and T5 (v9 T4 / location not run, A72 am. 5). Both failed only at T3 (PAD-UFES-20,
DermLIP split). The author's brief used the paired PAD error analysis of v8 / v9 vs DermLIP ViT-B/16 (e.g. v8 and ViT-B/16 each 351/461
correct, 312 both correct, 39 uniquely correct each) to motivate the hypothesis. Not seen: any v10, v11 or v12 score. T1–T5 have
been used for v8 / v9; v11's results on them are **adaptive benchmark evidence, not untouched confirmation**. A v11-only Holm family
does not correct for the whole programme (v7L … v12); every report lists all arms tried. No independent clinical cohort is available
on this machine; the need for one is stated as a limitation.

## Feature blocks (frozen encoders, extracted once, joined by explicit image keys)

- **G (whole image):** DermLIP ViT-B/16 (`open_clip_hf-hub:redlessone/DermLIP_ViT-B-16`), extracted with the Derm1M reference linear-probe
  pipeline used by the E7 gates (`models.get_encoder` → Resize 256, CenterCrop 224, ImageNet normalisation;
  `extract_features_from_dataloader` → `model.encode_image`, unnormalised, 512-d); one standard full-image view, no TTA. Verified:
  identical to Derm1M's own `Derm_Dataset` path (max |diff| 0.0 on 64 PAD and 64 HAM training images); HAM_clean and the E7 HAM files
  are byte-identical (10,015 / 10,015). **PAD source:** E7 PAD images are 400 × 400 PNG; P27 copies are original-size JPEG. T3 uses the
  E7 images for G (the comparator's own inputs) and P27 for L (v8's existing features); sensitivity: G from the P27 copies.
  E5 (P27 population) uses P27 for both. Code: `scripts/replication/v11/gfeat.py`; cache `/workspace/data/v11/G/`.
- **L (local, v8):** the features of v8's frozen configuration `V2 | pd+dl` (before its head, logit adjustment and erasure), via
  `v8conf.X(tag, cfg, names)`: PanDerm-L 2 × 2048 + DermLIP PanDerm-B 2 × 1536 = 7,168-d (masked full frame, ring zoom; last-4-block
  CLS ‖ mean; D4).
- **P (PanDerm-L whole frame, control only):** v8feats `pd`, view `whole` (2048-d, D4).

## Head (one fit; prototype `v11_probe.py`, float64, deterministic)

Per training partition: coordinate means and population SDs (floor 1e-6) per block from training rows only; standardise; L2-normalise
each block per image (floor 1e-12); x = [g ‖ α · q · l]; multinomial softmax, unpenalised intercept, zero init, loss
Σ CE + ‖W‖²_F / (2C); L-BFGS-B, max 500 iterations, ftol 1e-10 (a retry may raise iterations only). No prior correction, class
weighting, averaging, voting, TTA, metadata or test-fitted transform. q = 1 for A.

## Arms

| ID | Blocks | Role |
|---|---|---|
| **A** | G + α·L (q = 1) | **only primary candidate** |
| G | G only | control: new head on the missing encoder alone |
| L | L only | control: v8 features with the new head (no prior adjustment) |
| P+L | P + α·L | control: does restoring the whole field of view with PanDerm explain it? |
| A-small | G + α·(PanDerm-L masked ‖ ring only) | cheaper two-encoder variant |
| G+Lm, G+Lz | G + α·(L masked views only / ring views only) | view ablations |
| B | G + α·q·L, q = mask stability | secondary (mask reliability), same α and per-task C as A |
| C | A + paired location-consistency penalty | secondary, exploratory (see below) |

Controls use the same C grid and validation information; P+L, A-small, G+Lm, G+Lz use A's frozen α. Controls never replace A.

- **B:** q = IoU(p > 0.4, p > 0.6) of the soft lesion map of the shared lesion U-Net (the model behind BCN `masks224` and P27 masks),
  recomputed before thresholding / largest component / fallback; q = 0 when p > 0.5 is empty or covers the whole image. HAM uses the
  supplied manual masks → q = 1 (B = A on HAM; stated). The mask source and the invalid-mask rate are reported. Stability ≠ correctness.
- **C:** loss_A + λ/(4K) · Σ_feasible training recipients (‖H(z_in − z0)‖² + ‖H(z_out − z0)‖²), H = centring across classes,
  λ = 1, A's α and per-task C; z_in / z_out = logits of the recipient with one procedural line overlay (seed 0, class-independent style)
  inside / outside its ROI (repository's low / high overlap criteria); the evaluation disc is never used for training edits. Compared
  with A and with ordinary augmentation on the same edits. C needs edited-image features for every block; it is run only if time and
  budget remain after A, the controls and B; if not run it is reported as unrun. D (ComBo-style adapter) is not run.

## Development (BCN20000 rs0–rs4 train / validation folds only; these folds were used earlier in the programme)

A: α ∈ {0.5, 1, 2}; within each split C ∈ {0.1, 1, 10, 100} by validation W-F1, exact ties → smaller C; mean of the five selected
validation W-F1 per α; among α within 0.002 of the best mean, the first in the order 1, 0.5, 2. All 60 A fits and every control fit are
logged (`results/v11/dev_log.csv`); controls do not switch the primary. Then `results/v11/frozen.json` (code commit, registration
commit, α, rules, seed, feature order, sources, split / key hashes, family, arms) is committed and pushed **before any v11
confirmation score**.

## Confirmation (each test set scored once, marker written first)

α fixed; per refitted task C ∈ {0.1, 1, 10, 100} on its designated validation partition only, by the task metric: W-F1 (T1, T4, T5),
accuracy (T2, T3; a change from the W-F1 selection of earlier arms; a W-F1-selection sensitivity is reported), AUROC on the
training-environment validation (E2, E5); ties → smaller C; never the reversed validation.

- T1 HAM_clean, W-F1 vs PanDerm's probe (descriptive: E6 gate not reproduced); T2 HAM (1,503) / T3 PAD (461) DermLIP LP splits,
  accuracy vs both reproduced DermLIP probes; T4 HAM re-splits vs R0 refitted; T5 BCN test folds vs R0 (E1), reported.
- **Primary criterion:** Holm once over every gate-reproduced T1–T3 comparison for **A** (currently four: T2 × 2, T3 × 2); "beaten" =
  diff > 0 and Holm p < 0.05; success = all beaten. Unrun comparisons, failed gates and ties are not wins. T4 / T5 / location cannot
  rescue a miss. Planning targets (not rules): PAD 0.81–0.82 accuracy with HAM ≥ 0.90.
- Statistics: `boot.FoldBoot`, 10,000 draws, seed 20261215, lesion (HAM, BCN) / patient (PAD) clusters, identical draws across
  compared arms; signed differences, 95 % intervals, raw and adjusted p (a bootstrap p of 0 is reported as < 1e-4).
- Robustness (separate): E5 PAD location re-run, inside reversed AUROC of A vs the refitted PanDerm probe (primary robustness contrast,
  patient-level 95 % interval); outside, clean and the comparison to v8L reported; E2 BCN protocol vs R0 and R7_df reported. B, C and
  other location comparisons exploratory.
- Context: balanced accuracy, macro / weighted F1, per-class recall, confusion matrices, calibration, correct-only-by-each counts,
  disagreement counts, incremental intervals vs G, L and v8; cost (time, peak VRAM, spend).

Budget: within the US$20 cap for P1 + v8 … v12 (A72); spend logged at each stage boundary and every 2 h.
