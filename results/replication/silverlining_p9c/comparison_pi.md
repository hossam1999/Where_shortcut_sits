# P9c — our arms (committed scores) vs SilverLining P9c (SECONDARY, per-image masks)

Disclosure (A69): calibrated paper-version re-implementation, decided after SilverLining failed to reproduce from its released code and after our arms' test scores were known; our arms are not re-run or re-tuned (committed scores); calibration (including the A63-P9c addenda: released attention block, debiaser checkpoint and length) can only favour SilverLining, so a win is conservative.

Holm family = 0 formal comparisons.

| setting | arm | ours | P9c | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |
|---|---|---|---|---|---|---|---|
| pnu_spatial | a: mask_cmc on the (earlier) target's classifier | 0.866 | 0.000 | +0.866 [+0.818, +0.909] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial | b: DINOv2 + mask_cmc | 0.986 | 0.000 | +0.986 [+0.973, +0.996] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial | c: U-MtE (label-free; information-matched) | 0.989 | 0.000 | +0.989 [+0.978, +0.997] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spatial | d: EfficientNet-B0 + mask_cmc | 0.983 | 0.000 | +0.983 [+0.970, +0.994] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral | a: mask_cmc on the (earlier) target's classifier | 0.777 | 0.571 | +0.206 [+0.137, +0.275] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral | b: DINOv2 + mask_cmc | 0.972 | 0.571 | +0.401 [+0.334, +0.465] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral | c: U-MtE (label-free; information-matched) | 0.971 | 0.571 | +0.400 [+0.334, +0.463] | — | — | secondary, per-image PSPNet masks, no verdict |
| pnu_spectral | d: EfficientNet-B0 + mask_cmc | 0.825 | 0.571 | +0.254 [+0.191, +0.317] | — | — | secondary, per-image PSPNet masks, no verdict |

Notes:
- pnu_both: no P9c final run (stopped by the author) -> no comparison
