# Claims (what the evidence supports, as of 2026-12-20)

## Supported (exploratory; reused test data)
- On CBDebug's ISIC splits, T4 exceeds our qualified CBDebug reproduction by +0.193 AUROC (adjusted 97.5 % [0.140, 0.246]),
  with different encoders and supervision.
- On PanDerm's released BCN20000 split, T4-9 (+0.060 wF1, adjusted [0.035, 0.085]) and T4-9b (+0.056, 95 % [0.033, 0.080]) exceed
  the official PanDerm-L probe reproduction; T4-9b also on BACC, AUROC and AP. This split is lesion-leaky.
- On five lesion-disjoint re-splits, T4-9 and T4-9b exceed the PanDerm probe on weighted AUROC and weighted AP (95 % intervals);
  T4-9b also on balanced accuracy (+0.078 [0.046, 0.115]).
- Class balancing (T4-9b) raises balanced accuracy over T4-9 by about 0.07 on both evaluations.

## Not supported
- T4-9 or T4-9b beating PanDerm on lesion-disjoint **weighted F1** (T4-9: adjusted interval includes 0; T4-9b: −0.001).
- Any advantage over v7L on lesion-disjoint data (ties on wF1, AUROC; v7L higher BACC than T4-9; higher AP than T4-9b).
- Nine-class shortcut robustness (not tested).
- The decision-rule pilot improving T4-9 (STOP on validation).
- Independent or unseen-hospital validation of any multiclass result.

## Retained elsewhere (unchanged)
Binary disc-reversal and CBDebug results of the manuscript, X1–X3 conclusions (X3: incremental effect not established).

## Method selection status
Primary multiclass variant: **T4-9** (retained by the decision pilot's STOP). T4-9b is a documented class-balanced alternative.
T4-LP failed its registered validation screen (2026-12-20) and is closed; T4-9 is retained permanently. T4-LP may not be described as an improvement.
