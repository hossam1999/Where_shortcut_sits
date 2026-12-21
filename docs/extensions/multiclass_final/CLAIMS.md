# Claims (what the evidence supports, as of 2026-12-20)

## Supported (exploratory; reused test data)
- On CBDebug's ISIC splits, T4 exceeds our qualified CBDebug reproduction by +0.193 AUROC (adjusted 97.5 % [0.140, 0.246]),
  with different encoders and supervision.
- On PanDerm's released BCN20000 split, T4-9 (+0.060 wF1, adjusted [0.035, 0.085]) and T4-9b (+0.056, 95 % [0.033, 0.080]) exceed
  the official PanDerm-L probe reproduction; T4-9b also on BACC, AUROC and AP. This split is lesion-leaky.
- On five lesion-disjoint re-splits, T4-9 and T4-9b exceed the PanDerm probe on weighted AUROC and weighted AP (95 % intervals);
  T4-9b also on balanced accuracy (+0.078 [0.046, 0.115]).
- Class balancing (T4-9b) raises balanced accuracy over T4-9 by about 0.07 on both evaluations.

- **T4-9-Z** (T4-9 + lesion ring-zoom view) exceeds the PanDerm probe on lesion-disjoint weighted F1, +0.026 [0.013, 0.039]
  (Bonferroni 97.5 % lower bound > 0), AUROC and AP, and on all four metrics of the released split (wF1 +0.089); it also exceeds T4-9
  on both evaluations (lesion-disjoint wF1 +0.012 [0.001, 0.022]). Adaptive on reused folds; needs a lesion box at inference;
  balanced accuracy stays far below v7L on lesion-disjoint data (−0.101).
  Post hoc (2026-12-21): a clean head on the same six blocks (WZ) does as well (T4-9-Z − WZ +0.0007 [−0.006, 0.007]),
  so the gain over PanDerm comes from the multi-block + zoom features, not the T4 package.

- **Post hoc, exploratory (2026-12-21 overnight)**: in a nine-class disc stress test T4-9-Z kept wF1 within 0.004 of clean while a clean
  WZ head lost 0.031 wF1 and 0.16 SCC recall (worst position T4-9-Z − WZ +0.027 [0.004, 0.051], perturbation sensitivity only).
  Report: `docs/extensions/overnight_20261221/MORNING_REPORT.md`.

## Not supported
- T4-9 or T4-9b (whole-image input) beating PanDerm on lesion-disjoint **weighted F1** (T4-9: adjusted interval includes 0; T4-9b: −0.001).
- Any advantage over v7L on lesion-disjoint data (ties on wF1, AUROC; v7L higher BACC than T4-9; higher AP than T4-9b).
- Nine-class shortcut robustness in general (only one cue, a melanoma-correlated disc, tested post hoc on 2026-12-21; see below).
- Any clean-accuracy benefit of the T4 training package itself on BCN nine-class or MILK10k (clean heads on the same features match it; 2026-12-21).
- The decision-rule pilot improving T4-9 (STOP on validation).
- Independent or unseen-hospital validation of any multiclass result.

## Retained elsewhere (unchanged)
Binary disc-reversal and CBDebug results of the manuscript, X1–X3 conclusions (X3: incremental effect not established).

## Method selection status
Primary multiclass variant: **T4-9-Z** (passed T4Z-20261220-v1). Its accuracy equals a clean head on the same features (2026-12-21); T4's distinct contribution is cue robustness. T4-9 remains the whole-image (mask-free) variant. T4-9b is a documented class-balanced alternative.
T4-LP failed its registered validation screen (2026-12-20) and is closed; T4-9 is retained permanently. T4-LP may not be described as an improvement.
