# Pre-registration: v9 — parameter-efficient fine-tuning of PanDerm-Large (fallback beside v8)

Registered 2026-12-15 ~22:00 UTC on the P1 machine, on the author's delegation ("If this failed I have no problem to search for other
solutions …" — "No go by yourself"), **before v8 is frozen and before any confirmation score of v8, v8L or v9 exists** (no file in
`results/v8/` other than code; no T1–T5 or location score). Amendment line A72 amendment 2 in `docs/PREREGISTRATION_REPLICATION.md`.
v9 is run **whatever v8's outcome**, and reported in full; nothing below depends on any v8 or v8L result.

## Method (fixed now)

- **Encoder:** PanDerm-Large, released weights (as v8). Base weights frozen; **LoRA** (Hu et al., ICLR 2022), rank 8, alpha 16, on the
  attention `qkv` and `proj` weights of all 24 blocks (weight parametrisation, so PanDerm's own forward is unchanged).
- **Views and pooling:** v7's two views [lesion-masked full frame ‖ ring_zoom] (armv3.mask_image, armv7.ring_zoom; the dataset's
  lesion masks as in v8), each pooled as v7 ([CLS ‖ mean patch token] averaged over the last 4 blocks after the final norm); the two
  2 × 2048-d pooled vectors are concatenated (4096-d) → one linear layer to the classes. One shared encoder for both views.
- **Training:** unweighted cross-entropy; AdamW (weight decay 0.01), LoRA learning rate η, head learning rate 10 η; batch 32 images
  (both views); at most 10 epochs, 1-epoch linear warm-up then cosine decay; automatic mixed precision (fp16, V100); augmentation: one
  random dihedral transform per image (applied to both views) and ColorJitter(0.1, 0.1, 0.1, 0.02); seed 0. **Early stopping on the
  split's validation set by weighted F1** (evaluated after every epoch, patience 3; the best epoch's weights are kept). No test-time
  augmentation anywhere (training, validation or test).
- **Development grid (2 configurations):** η ∈ {1e-4, 3e-4}. Fitted on each of BCN20000's five lesion-disjoint re-splits (rs0–rs4,
  `lesion_split.py`), **training and validation folds only**; selection by mean validation W-F1; ties within 0.002 → the smaller η.
  Every configuration logged in `results/v9/dev_log.csv`. The selected configuration is frozen (`results/v9/frozen.json` + commit
  hash) and pushed before any v9 confirmation score. The development adapters of the selected η (stored, not committed) score the
  BCN test folds once, after freezing (T5).

## Confirmation (each test set scored once, after v9 is frozen)

Exactly v8's tests, comparators and code paths (`docs/PREREGISTRATION_V8.md`, Amendment 1), each split's training set for fitting and
its validation set for early stopping:
- **T1** HAM10000, PanDerm's `HAM_clean.csv` split, W-F1 vs PanDerm's linear probe (E6 gate run); **T2 / T3** HAM10000 / PAD-UFES-20
  DermLIP splits (DermFM-Zero LP `meta.csv`), accuracy vs both DermLIP probes (E7 gate runs). **beaten** = gate reproduced, diff > 0
  and Holm-adjusted p < 0.05 over v9's own family (T1–T3 × reproduced comparators); 95 % lesion- / patient-level intervals beside.
- **T4** HAM re-splits vs PanDerm's probe refitted, **T5** BCN test folds vs R0 (E1): reported.
- **Location:** E2 protocol on the BCN folds (training-environment validation; discs rendered on the fly with E2's placements and
  presence; reported) and the E5 PAD-UFES-20 re-run (training-environment validation; v9 − PanDerm probe on inside reversed AUROC,
  patient-level bootstrap, 95 %; **beaten** if the interval lies above 0).
- **Disclosure (fixed now):** v9 adapts the encoder on each training set; the comparators are linear probes on frozen encoders. Every
  v9 claim is stated as "fine-tuned v9 vs the published linear probe", never as a like-for-like probe comparison.

## Order, budget, conduct

v8 / v8L first (A72 amendment 1 priority); v9 development and confirmation after the v8 / v8L confirmation is pushed; Part 2 resumes
after both (the author asked for a report before Part 2 resumes). Cap: the same US$20 for P1 + v8 + v9; if the projection exceeds it,
v9's location tests are dropped first (logged). No change after a v9 confirmation score exists; deviations are dated lines in
STATUS.md and appended amendment lines stating whether any confirmation score had been seen.
