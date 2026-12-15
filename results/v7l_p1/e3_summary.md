# E3 — matched CBDebug comparison (descriptive; P16 stands, no new verdict)

AUROC, mean over the five trap splits; difference with 95 % crossed split × image bootstrap interval (10,000). Location variants: validation in the training environment is primary, P16's reversed validation beside.

| task | validation | contrast | AUROC a | AUROC b | diff | 95 % interval |
|---|---|---|---|---|---|---|
| original | cbdebug | R7 - R5 (seven flags) | 0.7231 | 0.7210 | +0.0021 | [-0.0064, +0.0109] |
| original | cbdebug | adding flags within R5 | 0.7210 | 0.4900 | +0.2310 | [+0.2030, +0.2588] |
| original | cbdebug | adding flags within R7 | 0.7231 | 0.4900 | +0.2331 | [+0.2037, +0.2623] |
| outside | train_env | R7 - R5 (disc only) | 0.3971 | 0.3335 | +0.0635 | [+0.0488, +0.0794] |
| outside | train_env | R7 - R5 (disc + 7 flags) | 0.6330 | 0.6208 | +0.0123 | [-0.0112, +0.0443] |
| outside | train_env | adding flags within R5 | 0.6208 | 0.3335 | +0.2872 | [+0.2397, +0.3306] |
| outside | train_env | adding flags within R7 | 0.6330 | 0.3971 | +0.2360 | [+0.2062, +0.2672] |
| outside | train_env | R7 (disc + 7 flags) - R4 | 0.6330 | 0.3335 | +0.2995 | [+0.2680, +0.3325] |
| outside | reversed | R7 - R5 (disc only) | 0.4016 | 0.4202 | -0.0186 | [-0.0291, -0.0081] |
| outside | reversed | R7 - R5 (disc + 7 flags) | 0.6330 | 0.6366 | -0.0036 | [-0.0169, +0.0098] |
| outside | reversed | adding flags within R5 | 0.6366 | 0.4202 | +0.2164 | [+0.1894, +0.2445] |
| outside | reversed | adding flags within R7 | 0.6330 | 0.4016 | +0.2315 | [+0.2037, +0.2606] |
| outside | reversed | R7 (disc + 7 flags) - R4 | 0.6330 | 0.3458 | +0.2873 | [+0.2538, +0.3221] |
| inside | train_env | R7 - R5 (disc only) | 0.2989 | 0.1249 | +0.1740 | [+0.1382, +0.2116] |
| inside | train_env | R7 - R5 (disc + 7 flags) | 0.4773 | 0.1678 | +0.3096 | [+0.1652, +0.4148] |
| inside | train_env | adding flags within R5 | 0.1678 | 0.1249 | +0.0429 | [+0.0000, +0.1331] |
| inside | train_env | adding flags within R7 | 0.4773 | 0.2989 | +0.1784 | [+0.1210, +0.2300] |
| inside | train_env | R7 (disc + 7 flags) - R4 | 0.4773 | 0.1249 | +0.3524 | [+0.2841, +0.4159] |
| inside | reversed | R7 - R5 (disc only) | 0.3389 | 0.3270 | +0.0119 | [-0.0010, +0.0364] |
| inside | reversed | R7 - R5 (disc + 7 flags) | 0.5198 | 0.5223 | -0.0025 | [-0.0157, +0.0106] |
| inside | reversed | adding flags within R5 | 0.5223 | 0.3270 | +0.1953 | [+0.1615, +0.2312] |
| inside | reversed | adding flags within R7 | 0.5198 | 0.3389 | +0.1809 | [+0.1509, +0.2159] |
| inside | reversed | R7 (disc + 7 flags) - R4 | 0.5198 | 0.1814 | +0.3384 | [+0.2981, +0.3791] |

Original task: with no flag, R5 and R7 reduce to R4's head (no eraser), so 'disc only' has no analogue there and R4 is the no-flag row. Chosen C / mode / flags per split: `e3_chosen.csv`.
