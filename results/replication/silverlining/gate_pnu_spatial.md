# P9 gate — pnu_spatial — released code (A47/A49)

A52 disclosure: the paper-version cleaning was decided after two released-code seeds of pnu_spatial were seen; the change can only favour SilverLining (it removes the released code's destructive masking); the released code uses test-time bias labels (engine/slvr_utils.py:8-42, 115-122). A57 disclosure: the extension to three configurations (released defaults, released algorithm with the paper's settings, paper version) was decided after seeing released-algorithm results with the paper's settings; every added configuration can only favour SilverLining. This gate is one configuration (released algorithm, paper settings, A49); per A57 a setting counts as reproduced if any configuration passes.

Counter-shortcut AUROC = AUROC on the 312-image counter-shortcut half of the 624-image counter test (A49); clean half beside. Seeds 10, 11, 12. Selection: best clean-validation AUROC (their code).

| method | counter-shortcut AUROC (mean ± SD) | Table 1 | gap | clean half | selected clean-val AUROC |
|---|---|---|---|---|---|
| ERM | 0.009 ± 0.015 | 0.02 | -0.011 | 0.923 | 0.979 |
| SLVR (Spatial) | 0.031 ± 0.052 | 0.93 | -0.899 | 0.927 | 0.970 |
| SLVR (Spectral) | 0.000 ± 0.000 | 0.93 | -0.930 | 0.915 | 0.974 |
| SLVR (Both) | 0.004 ± 0.005 | 0.95 | -0.946 | 0.931 | 0.980 |

**Gate (SLVR (Spatial) vs 0.93): gap -0.8988 → FAIL at 0.05; fail at 0.03.** ERM check: 0.009 vs 0.02. **Label: released code: not reproduced** (paper-code difference and test-time bias labels: see disclosure).
Best variant by validation (A51 (1)): SLVR (Both).

| run | seed | counter-shortcut | clean half | all 624 | test (aligned) shortcut half |
|---|---|---|---|---|---|
| ERM | 10 | 0.000 | 0.927 | 0.313 | 1.000 |
| ERM | 11 | 0.000 | 0.914 | 0.363 | 1.000 |
| ERM | 12 | 0.025 | 0.928 | 0.467 | 1.000 |
| SLVR (Spatial) | 10 | 0.091 | 0.930 | 0.485 | 1.000 |
| SLVR (Spatial) | 11 | 0.001 | 0.921 | 0.396 | 1.000 |
| SLVR (Spatial) | 12 | 0.002 | 0.932 | 0.416 | 1.000 |
| SLVR (Spectral) | 10 | 0.000 | 0.924 | 0.389 | 1.000 |
| SLVR (Spectral) | 11 | 0.000 | 0.908 | 0.269 | 1.000 |
| SLVR (Spectral) | 12 | 0.000 | 0.913 | 0.326 | 1.000 |
| SLVR (Both) | 10 | 0.009 | 0.940 | 0.447 | 1.000 |
| SLVR (Both) | 11 | 0.002 | 0.914 | 0.443 | 1.000 |
| SLVR (Both) | 12 | 0.000 | 0.939 | 0.380 | 1.000 |
