# P6b reported clean check (A42/A44; NOT part of the verdict) — AUROC on test_bias_0_1

Models trained at the given bias; arms b, c, d values from `results/replication/epvt/arms/clean_check_bias1_0.9.csv` (unchanged).

| bias (training) | arm | arm clean AUROC | PLDG clean AUROC | Δ | within PLDG − 0.01 |
|---|---|---|---|---|---|
| 1 | a_pldg_mask_cmc | 0.893 | 0.905 | -0.011 | no |
| 1 | b_dino518_mask_cmc | 0.889 | 0.905 | -0.015 | no |
| 1 | c_umte | 0.870 | 0.905 | -0.035 | no |
| 1 | d_effb0_mask_cmc | 0.924 | 0.905 | +0.020 | yes |
