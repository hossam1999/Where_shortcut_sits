# P6c — our arms (committed scores) vs PLDG P6c (calibrated paper-version re-implementation)

Disclosure (A69): decided after PLDG failed to reproduce from its released code and after our arms' scores were known; arms not re-run or re-tuned; calibration can only favour PLDG. Arms a, b, d use artifact labels at training time, PLDG does not (A45).

Formal: True. Holm over 4.

| arm | ours | P6c | Δ [95 % CI] | Holm p | Holm-adjusted CI | verdict |
|---|---|---|---|---|---|---|
| a: mask_cmc on P6b's PLDG features (labelled) | 0.755 | 0.593 | +0.162 [+0.136, +0.189] | 0.0004 | [+0.130, +0.196] | beaten |
| b: DINOv2 + mask_cmc (labelled) | 0.782 | 0.593 | +0.189 [+0.172, +0.206] | 0.0004 | [+0.168, +0.210] | beaten |
| c: U-MtE (label-free; information-matched, A45) | 0.625 | 0.593 | +0.032 [+0.015, +0.048] | 0.0004 | [+0.015, +0.048] | beaten |
| d: EfficientNet-B0 + mask_cmc (labelled) | 0.718 | 0.593 | +0.125 [+0.108, +0.142] | 0.0004 | [+0.106, +0.144] | beaten |
