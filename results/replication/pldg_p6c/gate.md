# P6c — PLDG, calibrated paper-version re-implementation: gate distance (A63-P6c)

Frozen configuration {'c1': 'own', 'c2': 'global', 'c3': 'pooled'} (calibration AUROC 0.7153, reached = True). test_bias_1_1 ROC-AUC, best-validation checkpoint, each seed scored once; clean check test_bias_0_1 beside.

| seed | test_bias_1_1 | test_bias_0_1 | validations | best val |
|---|---|---|---|---|
| 0 | 0.6071 | 0.9071 | 68 | 0.9546 |
| 1 | 0.5910 | 0.8975 | 46 | 0.9553 |
| 2 | 0.5945 | 0.9002 | 41 | 0.9551 |
| 3 | 0.5853 | 0.9054 | 60 | 0.9607 |
| 4 | 0.5877 | 0.9024 | 53 | 0.9552 |

**Mean 0.5931 (SD 0.0085) vs 0.714: gap -0.1209 → 0.05: fail; 0.03: fail** (fail).
