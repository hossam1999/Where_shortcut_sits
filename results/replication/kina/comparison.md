# P11 — our arms vs DCSM (A62)

Lung ROI: fixed population template (primary, A51/A62). Test sets: 50 aligned + 50 misaligned images. Means with crossed run × image bootstrap 95 % CIs (10,000). Heads selected on the validation fairness score (their criterion). DCSM and the arms a, b, d use the Drain labels for training/selection (information-matched, A62).

| method | runs | aligned AUROC [CI] | **misaligned AUROC** [CI] | fairness score [CI] |
|---|---|---|---|---|
| DCSM (their code) | 10 | 0.772 [0.626, 0.901] | **0.885 [0.778, 0.963]** | 0.824 [0.724, 0.905] |
| ERM* (their code) | 10 | 0.921 [0.812, 0.999] | **0.694 [0.537, 0.836]** | 0.792 [0.673, 0.884] |
| a mask_cmc on MedImageInsight (Drain labels) | 1 | 0.752 [0.596, 0.884] | **0.837 [0.711, 0.939]** | 0.792 [0.684, 0.877] |
| b DINOv2 + mask_cmc (Drain labels) | 1 | 0.674 [0.508, 0.823] | **0.581 [0.411, 0.745]** | 0.624 [0.491, 0.734] |
| c U-MtE (label-free; reported) | 1 | 0.805 [0.668, 0.927] | **0.339 [0.188, 0.502]** | 0.477 [0.303, 0.623] |
| d EfficientNet-B0 + mask_cmc (Drain labels) | 10 | 0.826 [0.715, 0.919] | **0.423 [0.281, 0.571]** | 0.558 [0.414, 0.673] |
| ERM (DINOv2 unmasked + logistic) | 1 | 0.842 [0.721, 0.941] | **0.387 [0.221, 0.558]** | 0.530 [0.350, 0.674] |
| ROI masking alone (DINOv2 + logistic) | 1 | 0.802 [0.663, 0.923] | **0.301 [0.160, 0.459]** | 0.437 [0.264, 0.588] |

Differences vs DCSM (paired per DCSM run; Holm over the 3 arms a, b, d):

| arm | Δ misaligned [95 % CI] | Holm-adj. CI | p Holm | Δ aligned [CI] | Δ fairness [CI] | fairness ≥ DCSM | tier | beaten |
|---|---|---|---|---|---|---|---|---|
| a mask_cmc on MedImageInsight (Drain labels) | -0.048 [-0.112, +0.013] | [-0.112, +0.013] | 0.1208 | -0.020 [-0.119, +0.069] | -0.032 [-0.095, +0.027] | no | formal (gate passed) | no |
| b DINOv2 + mask_cmc (Drain labels) | -0.304 [-0.461, -0.147] | [-0.484, -0.128] | 0.0004 | -0.099 [-0.262, +0.060] | -0.201 [-0.328, -0.083] | no | formal (gate passed) | no |
| d EfficientNet-B0 + mask_cmc (Drain labels) | -0.461 [-0.600, -0.321] | [-0.630, -0.285] | 0.0003 | +0.054 [-0.094, +0.212] | -0.267 [-0.417, -0.130] | no | formal (gate passed) | no |
| c U-MtE (label-free; reported) | -0.545 [-0.698, -0.389] | — | — | +0.032 [-0.147, +0.215] | -0.347 [-0.528, -0.182] | no | reported (not in the Holm family) | — |
| ROI masking alone (DINOv2 + logistic) | -0.584 [-0.730, -0.426] | — | — | +0.029 [-0.153, +0.208] | -0.387 [-0.565, -0.218] | no | reported (not in the Holm family) | — |
| ERM (DINOv2 unmasked + logistic) | -0.497 [-0.667, -0.329] | — | — | +0.069 [-0.071, +0.208] | -0.294 [-0.482, -0.137] | no | reported (not in the Holm family) | — |
| ERM* (their code) | -0.190 [-0.288, -0.105] | — | — | +0.149 [+0.057, +0.260] | -0.032 [-0.128, +0.061] | no | reported (not in the Holm family) | — |
