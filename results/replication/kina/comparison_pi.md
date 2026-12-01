# P11 — our arms vs DCSM (A62) — SECONDARY ROI (per-image masks), no verdict

Lung ROI: per-image PSPNet masks (secondary). Test sets: 50 aligned + 50 misaligned images. Means with crossed run × image bootstrap 95 % CIs (10,000). Heads selected on the validation fairness score (their criterion). DCSM and the arms a, b, d use the Drain labels for training/selection (information-matched, A62).

| method | runs | aligned AUROC [CI] | **misaligned AUROC** [CI] | fairness score [CI] |
|---|---|---|---|---|
| DCSM (their code) | 10 | 0.772 [0.626, 0.901] | **0.885 [0.778, 0.963]** | 0.824 [0.724, 0.905] |
| ERM* (their code) | 10 | 0.921 [0.812, 0.999] | **0.694 [0.537, 0.836]** | 0.792 [0.673, 0.884] |
| a mask_cmc on MedImageInsight (Drain labels) | 1 | 0.707 [0.551, 0.845] | **0.886 [0.783, 0.966]** | 0.787 [0.675, 0.874] |
| b DINOv2 + mask_cmc (Drain labels) | 1 | 0.682 [0.523, 0.830] | **0.648 [0.480, 0.807]** | 0.664 [0.539, 0.771] |
| c U-MtE (label-free; reported) | 1 | 0.835 [0.707, 0.940] | **0.330 [0.176, 0.492]** | 0.473 [0.292, 0.620] |
| d EfficientNet-B0 + mask_cmc (Drain labels) | 10 | 0.835 [0.731, 0.919] | **0.389 [0.246, 0.542]** | 0.526 [0.374, 0.653] |
| ROI masking alone (DINOv2 + logistic) | 1 | 0.810 [0.673, 0.927] | **0.309 [0.164, 0.468]** | 0.447 [0.271, 0.595] |

Differences vs DCSM (paired per DCSM run; Holm over the 3 arms a, b, d — not applied: secondary ROI):

| arm | Δ misaligned [95 % CI] | Holm-adj. CI | p Holm | Δ aligned [CI] | Δ fairness [CI] | fairness ≥ DCSM | tier | beaten |
|---|---|---|---|---|---|---|---|---|
| a mask_cmc on MedImageInsight (Drain labels) | +0.002 [-0.058, +0.061] | — | — | -0.065 [-0.176, +0.035] | -0.038 [-0.112, +0.028] | no | secondary ROI, no verdict | — |
| b DINOv2 + mask_cmc (Drain labels) | -0.237 [-0.394, -0.084] | — | — | -0.091 [-0.248, +0.061] | -0.160 [-0.281, -0.049] | no | secondary ROI, no verdict | — |
| d EfficientNet-B0 + mask_cmc (Drain labels) | -0.496 [-0.637, -0.350] | — | — | +0.063 [-0.079, +0.213] | -0.299 [-0.456, -0.156] | no | secondary ROI, no verdict | — |
| c U-MtE (label-free; reported) | -0.555 [-0.699, -0.404] | — | — | +0.063 [-0.090, +0.217] | -0.352 [-0.532, -0.193] | no | secondary ROI, no verdict | — |
| ROI masking alone (DINOv2 + logistic) | -0.576 [-0.717, -0.430] | — | — | +0.037 [-0.117, +0.191] | -0.377 [-0.555, -0.222] | no | secondary ROI, no verdict | — |
| ERM* (their code) | -0.190 [-0.288, -0.105] | — | — | +0.149 [+0.057, +0.260] | -0.032 [-0.128, +0.061] | no | secondary ROI, no verdict | — |
