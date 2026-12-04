# P9c — our arms (committed scores) vs SilverLining P9c (PRIMARY, template ROI)

Disclosure (A69): calibrated paper-version re-implementation, decided after SilverLining failed to reproduce from its released code and after our arms' test scores were known; our arms are not re-run or re-tuned (committed scores); calibration (including the A63-P9c addenda: released attention block, debiaser checkpoint and length) can only favour SilverLining, so a win is conservative.

Holm family = 0 formal comparisons.

| setting | arm | ours | P9c | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |
|---|---|---|---|---|---|---|---|
| pnu_spatial | a: mask_cmc on the (earlier) target's classifier | 0.932 | 0.000 | +0.932 [+0.901, +0.960] | — | — | descriptive (calibration not reached) |
| pnu_spatial | b: DINOv2 + mask_cmc | 0.989 | 0.000 | +0.989 [+0.980, +0.996] | — | — | descriptive (calibration not reached) |
| pnu_spatial | c: U-MtE (label-free; information-matched) | 0.990 | 0.000 | +0.990 [+0.980, +0.997] | — | — | descriptive (calibration not reached) |
| pnu_spatial | d: EfficientNet-B0 + mask_cmc | 0.986 | 0.000 | +0.986 [+0.974, +0.996] | — | — | descriptive (calibration not reached) |
| pnu_spectral | a: mask_cmc on the (earlier) target's classifier | 0.815 | 0.571 | +0.244 [+0.181, +0.307] | — | — | descriptive (calibration not reached) |
| pnu_spectral | b: DINOv2 + mask_cmc | 0.980 | 0.571 | +0.409 [+0.346, +0.470] | — | — | descriptive (calibration not reached) |
| pnu_spectral | c: U-MtE (label-free; information-matched) | 0.979 | 0.571 | +0.408 [+0.345, +0.468] | — | — | descriptive (calibration not reached) |
| pnu_spectral | d: EfficientNet-B0 + mask_cmc | 0.830 | 0.571 | +0.259 [+0.196, +0.322] | — | — | descriptive (calibration not reached) |

Notes:
- pnu_both: no P9c final run (stopped by the author) -> no comparison
