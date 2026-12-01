# P6b — our arms vs our PLDG (A44, A45, A53, A55; machine 4)

Test AUROC on `test_bias_<b>_1`, each arm scored once; crossed seed × image bootstrap (10,000) vs our PLDG's seeds (arm a seed by seed; arms b, c, d — committed P6 scores, unchanged — paired with every PLDG seed). Holm over the 4 comparisons actually run (A53). 'beaten' = section 2 (higher mean, 95 % CI above 0, Holm p < 0.05), only where the bias level passed the gate; otherwise second-tier (descriptive).
**Arm c (U-MtE, label-free) is the information-matched comparison (A45); arms a, b, d use artifact labels at training time, which PLDG does not use.**

| bias | arm | labels | arm mean | PLDG mean | Δ [95 % CI] | Holm-adjusted CI | p (unadj.) | p Holm | tier | beaten |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a_pldg_mask_cmc | artifact labels | 0.755 | 0.595 | +0.160 [+0.120, +0.201] | [+0.112, +0.213] | 0.0001 | 0.0004 | second-tier (descriptive) | — |
| 1 | b_dino518_mask_cmc | artifact labels | 0.782 | 0.595 | +0.187 [+0.162, +0.213] | [+0.156, +0.219] | 0.0001 | 0.0004 | second-tier (descriptive) | — |
| 1 | c_umte | **label-free** | 0.625 | 0.595 | +0.030 [+0.005, +0.055] | [+0.005, +0.055] | 0.0178 | 0.0178 | second-tier (descriptive) | — |
| 1 | d_effb0_mask_cmc | artifact labels | 0.718 | 0.595 | +0.123 [+0.098, +0.149] | [+0.095, +0.153] | 0.0001 | 0.0004 | second-tier (descriptive) | — |

Reference (committed P6 runs, 5 seeds): bias 1: ERM 0.668, EPVT 0.696
