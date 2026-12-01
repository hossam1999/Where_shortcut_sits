# P6b — PLDG reproduction gate (A44; machine 4)

Our runs of the released PLDG skin trainer (`train_latent_epvt.py` @ 1dd9999, `Latent_EPVT`, 4 pseudo-domains, clustering at epochs 0 and 10, prompt length 4, batch 130 fp32, 100 epochs = 9,501 steps, patience 22 on `val_bias_<b>_1` ROC-AUC), best-validation checkpoint scored once on `test_bias_<b>_1`. Target = PLDG Fig. 8 (ERM digitised + PLDG−ERM label). Pass if |5-seed mean − target| ≤ 0.05 (A38/A44); also reported against 0.03.

| bias | seeds | test AUROC per seed | mean (SD) | target | gap | pass (0.05) | within 0.03 | our ERM (5 seeds) | ERM in Fig. 8 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5 | 0.606, 0.562, 0.614, 0.573, 0.619 | 0.595 (0.026) | 0.714 | -0.119 | **no** | no | 0.668 | 0.653 |
| 0.9 | 0 | — | — | 0.786 | — | not run | — | 0.762 | 0.762 |

Per run: validations run, best validation ROC-AUC (epoch), clean AUROC on `test_bias_0_1` (reported, not part of the gate).

| bias | seed | validations | best val ROC-AUC (epoch) | clean AUROC |
|---|---|---|---|---|
| 1 | 0 | 58 | 0.9561 (35) | 0.909 |
| 1 | 1 | 36 | 0.9523 (13) | 0.886 |
| 1 | 2 | 101 | 0.9654 (81) | 0.916 |
| 1 | 3 | 47 | 0.9577 (24) | 0.901 |
| 1 | 4 | 76 | 0.9579 (53) | 0.912 |

A bias level with fewer than 5 seeds has no gate (A53: reported as partial, no verdict).
