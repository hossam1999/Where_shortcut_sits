# v17 — multi-layer DermFM-Zero features with view averaging, on G+L (registration)

Registered 2026-12-16 (UTC time in the commit; A72 amendment 17). The author asked the agent to design v17 itself ("based on science")
and to keep developing until a solution beats the papers. v17 was developed by the agent on non-test rows only.

## 0. Disclosure

- **Adaptive.** v17 was designed after the v8–v16 test results were seen, including that every earlier solution fails only PAD vs
  DermFM-Zero-Open (v16 run: G+L 379, v14 374, v16 377, Open 370 / 461).
- **Test rows were not used in development.** About 30 configurations were tried on development data; all are listed in
  `results/v17/dev_log.csv`.
- **Same success rule as v16** (v16 Amendment 3, the author's rule). v17 must beat:
  - DermFM-Zero-Open on HAM T2 and PAD T3 (Holm-2), the cell every earlier solution failed;
  - DermLIP ViT-B/16 and PanDerm-B on HAM and PAD (Holm-4), which earlier solutions passed.
  - All 6 cells must be beaten. PAD patient-disjoint vs the three probes is reported, not required.
- **Inference input:** one image (8 rotations / flips of its official 224 crop) and its mask, which feeds L. Same disclosure as v13 on
  the manual HAM masks and predicted PAD masks.

## 1. Scientific basis

- **Intermediate representations** (Evci et al., 2022, *Head2Toe*; also layer-wise probing of ViTs). Linear probes on intermediate
  blocks transfer better than the final block alone when the target domain differs from pretraining. Smartphone clinical photos
  (PAD) differ from much of the dermoscopy-heavy pretraining data.
- **Orientation invariance.** Skin-lesion diagnosis does not depend on image orientation. Averaging the frozen features over the 8
  dihedral transforms (4 rotations × flip) of the official 224 crop removes orientation noise from the representation; the classic
  routes to this are augmentation invariance and test-time augmentation. The average is used for training and testing alike.

## 2. Features (label-free; `scripts/replication/v17/v17feat.py`)

- **Model and preprocessing:** DermFM-Zero-Open, the pinned fork, the official transform (Resize 256 / CenterCrop 224 / mean = SD =
  0.5), fp32 forward.
- **Pass:** each image is fed as 8 dihedral views of the 224 tensor. Saved per view: the mean patch token after blocks 6, 9, 12, 15,
  18 and 21 (pre-norm), plus G (the official pooled pre-head feature). Stored as float16 in `/workspace/data/v17/{pad,ham}.npz`.
- **Check:** view 0's G equals the cached v13 G within float16 rounding (max |Δ| 9.7e-4, relative 2.6e-4 on PAD).
- **Timing:** PAD 2,298 images in 192 s; HAM 10,015 in about 19 min.

## 3. Development (non-test rows only)

**Data and metrics.** Development used E7 PAD train + val (1,837 images):
- (a) 5-fold patient-grouped CV (seed 17), pooled out-of-fold accuracy;
- (b) E7 PAD val with fitting on train;
- (c) E7 HAM val (500) with fitting on train.

The official Open probe was also run on the dev folds (its code, its own validation fold), and candidates were refitted on exactly
its training rows.

| Configuration (C) | PAD grouped CV / 1,837 | PAD val / 344 | HAM val / 500 |
|---|---|---|---|
| G (1) | 1,448 | 270 | — |
| G+L (1) — v13 base | 1,463 | 275 | 467 (C 10) |
| G+L, 8-view mean (1) | 1,476 | 278 | 470 (C 10) |
| blocks 15 / 18 / 21 + G + L, 8-view mean (1) | 1,481 | 285 | 467 (C 10) |
| same, α 0.5 (1) — **v17 PAD** | **1,489** | 282 | 462 (C 10) |
| same + PanDerm whole-image block | 1,476–1,480 | 282–288 | — |
| all 7 blocks + L, 8-view mean | 1,464 | 286 | — |

**Against Open on identical training rows** (dev folds, 3 training folds each):

| | Correct / 1,837 | Fixes / breaks vs Open | Net vs Open |
|---|---|---|---|
| Open | 1,392 | — | — |
| G+L | 1,450 | 126 / 68 | +58 |
| v17 configuration | 1,476 | 143 / 59 | +84 |

Training on the 8 views as separate rows was no better than averaging, so it was not used.

## 4. Frozen method

- **Blocks:** [block-15 mean, block-18 mean, block-21 mean, G], each averaged over the 8 views, plus E7 L (7,168-d, unchanged from
  v13).
- **Head:** BlockProbe as in v13: training-only per-block standardisation and unit norm, block weights 1, 1, 1, 1, α; multinomial
  L-BFGS.
- **Settings:**
  - PAD: α 0.5, C 1 (best development grouped CV).
  - HAM: α 1, C 10 (best HAM validation over α ∈ {0.5, 1}, C ∈ {1, 3, 10, 30}).
- **Fitting:** on E7 training rows only.
- **Unseen-patient PAD** (reported only): refit in each of the v16 run's five patient-disjoint folds on that fold's training rows,
  with the PAD settings.

## 5. Scoring (once) and decision

- **Marker:** `results/v17/scored/all.started` is written before any test prediction.
- **References:** the paper-probe predictions saved by the v16 run (`results/v16/scores.csv.gz`; Open, DermLIP ViT-B/16, DermLIP
  PanDerm-B on HAM T2, PAD T3 and grouped PAD).
- **Inference:** `compare_v16.compare`, a paired cluster bootstrap (lesion for HAM, patient for PAD, patients within folds for grouped
  PAD), 10,000 draws, seed 20261215.
- **Families:** primary vs Open (HAM, PAD; Holm-2); thesis vs DermLIP (HAM, PAD × 2; Holm-4); unseen patients (reported, Holm-3).
- **Verdict:** `V17_SUCCESS` only if all 6 required cells have a positive difference and Holm p < 0.05.
- **Reporting:** every cell's counts, intervals and p are reported whatever the result.
