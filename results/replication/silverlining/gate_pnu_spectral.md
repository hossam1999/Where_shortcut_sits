# P9 gate — pnu_spectral — released code (A47/A49)

A52 disclosure: the paper-version cleaning was decided after two released-code seeds of pnu_spatial were seen; the change can only favour SilverLining (it removes the released code's destructive masking); the released code uses test-time bias labels (engine/slvr_utils.py:8-42, 115-122). A57 disclosure: the extension to three configurations (released defaults, released algorithm with the paper's settings, paper version) was decided after seeing released-algorithm results with the paper's settings; every added configuration can only favour SilverLining. This gate is one configuration (released algorithm, paper settings, A49); per A57 a setting counts as reproduced if any configuration passes.

Counter-shortcut AUROC = AUROC on the 312-image counter-shortcut half of the 624-image counter test (A49); clean half beside. Seeds 10, 11, 12. Selection: best clean-validation AUROC (their code).

| method | counter-shortcut AUROC (mean ± SD) | Table 1 | gap | clean half | selected clean-val AUROC |
|---|---|---|---|---|---|
| ERM | 0.593 ± 0.066 | 0.70 | -0.107 | 0.920 | 0.968 |
| SLVR (Spatial) | 0.460 ± 0.028 | 0.92 | -0.460 | 0.913 | 0.972 |
| SLVR (Spectral) | 0.582 ± 0.004 | 0.97 | -0.388 | 0.917 | 0.964 |
| SLVR (Both) (2 seeds) | 0.516 ± 0.011 | 0.91 | -0.394 | 0.912 | 0.968 |

**Gate (SLVR (Spectral) vs 0.97): gap -0.3882 → FAIL at 0.05; fail at 0.03.** ERM check: 0.593 vs 0.70. **Label: released code: not reproduced** (paper-code difference and test-time bias labels: see disclosure).
Best variant by validation (A51 (1)): SLVR (Spatial) — provisional: runs missing on this machine (A57): SLVR (Both) seed 12.

| run | seed | counter-shortcut | clean half | all 624 | test (aligned) shortcut half |
|---|---|---|---|---|---|
| ERM | 10 | 0.662 | 0.923 | 0.808 | 0.998 |
| ERM | 11 | 0.586 | 0.919 | 0.766 | 0.998 |
| ERM | 12 | 0.530 | 0.917 | 0.743 | 0.998 |
| SLVR (Spatial) | 10 | 0.471 | 0.918 | 0.712 | 0.998 |
| SLVR (Spatial) | 11 | 0.481 | 0.919 | 0.726 | 0.998 |
| SLVR (Spatial) | 12 | 0.429 | 0.901 | 0.676 | 0.998 |
| SLVR (Spectral) | 10 | 0.585 | 0.917 | 0.765 | 0.998 |
| SLVR (Spectral) | 11 | 0.582 | 0.914 | 0.765 | 0.997 |
| SLVR (Spectral) | 12 | 0.578 | 0.920 | 0.765 | 0.996 |
| SLVR (Both) | 10 | 0.508 | 0.908 | 0.721 | 0.999 |
| SLVR (Both) | 11 | 0.524 | 0.916 | 0.734 | 0.999 |
