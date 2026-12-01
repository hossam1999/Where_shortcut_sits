# P9 SilverLining — gates of every configuration (machine 5; A47, A49, A52, A57, A59, A60)

A52 disclosure: the paper-version cleaning was decided after two released-code seeds of pnu_spatial were seen; the change can only favour SilverLining; the released code uses test-time bias labels (engine/slvr_utils.py:8-42, 115-122). A57 disclosure: the extension to three configurations (released defaults, released algorithm with the paper's settings, paper version) was decided after seeing released-algorithm results with the paper's settings; every added configuration can only favour SilverLining. A59 disclosure: the futility rule and the reduced machine-5 order were decided after the A49 results and P8 sets 1-2 were seen; they only stop runs early and never change a run.

Metric: AUROC on the counter-shortcut half (312 images) of the 624-image counter test (A49); clean half beside. Seeds 10, 11, 12. Selection: best clean-validation AUROC (their code). Gate: |3-seed mean − published| ≤ 0.05 (0.03 also reported).

## Gates (the setting's own variant)

| setting | configuration | seeds | mean ± SD | published | gap | 0.05 | 0.03 | status |
|---|---|---|---|---|---|---|---|---|
| pnu_spatial | rd | 3 | 0.276 ± 0.433 | 0.93 | -0.654 | fail | fail | FAIL |
| pnu_spatial | a49 | 3 | 0.031 ± 0.052 | 0.93 | -0.899 | fail | fail | FAIL |
| pnu_spatial | a52 | — | — | | | | | not run (A59 item 3: its class-mean patch union covers 52 / 52 / 0 % of the "R" and 11 / 0 / 0 % of the "L" across seeds, so it cannot remove the shortcut) |
| pnu_spectral | rd | 3 | 0.706 ± 0.031 | 0.97 | -0.264 | fail | fail | FAIL |
| pnu_spectral | a49 | 3 | 0.582 ± 0.004 | 0.97 | -0.388 | fail | fail | FAIL |
| pnu_spectral | a52 | 1 | 0.537 | 0.97 | -0.433 | fail | fail | failed by futility after 1 seed (A59) |
| pnu_both | rd | 1 | 0.001 | 0.94 | -0.939 | fail | fail | failed by futility after 1 seed (A59) |
| pnu_both | a49 | 1 | 0.009 | 0.94 | -0.931 | fail | fail | failed by futility after 1 seed (A59) |
| pnu_both | a52 | 1 | 0.003 | 0.94 | -0.937 | fail | fail | failed by futility after 1 seed (A59) |

## Setting verdicts (A57)

- **pnu_spatial: not reproduced (second-tier)** — comparison target: rd SLVR (Both) (A57: no configuration passes -> second-tier, descriptive, against the best configuration run = highest mean clean-validation AUROC among variant runs with 3 seeds).
- **pnu_spectral: not reproduced (second-tier)** — comparison target: rd SLVR (Spectral) (A57: no configuration passes -> second-tier, descriptive, against the best configuration run = highest mean clean-validation AUROC among variant runs with 3 seeds).
- **pnu_both: not reproduced (second-tier)** — comparison target: a49 SLVR (Both) (A57: no configuration passes -> second-tier, descriptive, against the best configuration run = highest mean clean-validation AUROC among variant runs with 3 seeds (none had 3 seeds: best single-seed)).

## Every configuration × method

| setting | cfg | method | seeds | counter-shortcut mean ± SD | published | gap | clean half | clean-val (selected) |
|---|---|---|---|---|---|---|---|---|
| pnu_both | a49 | SLVR (Both) | 10 | 0.009 | 0.94 | -0.931 | 0.911 | 0.9803 |
| pnu_both | a52 | SLVR (Both) | 10 | 0.003 | 0.94 | -0.937 | 0.922 | 0.9783 |
| pnu_both | rd | SLVR (Both) | 10 | 0.001 | 0.94 | -0.939 | 0.900 | 0.9621 |
| pnu_spatial | a49 | ERM | 10,11,12 | 0.009 ± 0.015 | 0.02 | -0.011 | 0.923 | 0.9791 |
| pnu_spatial | a49 | SLVR (Spatial) | 10,11,12 | 0.031 ± 0.052 | 0.93 | -0.899 | 0.927 | 0.9701 |
| pnu_spatial | a49 | SLVR (Spectral) | 10,11,12 | 0.000 ± 0.000 | 0.93 | -0.930 | 0.915 | 0.9745 |
| pnu_spatial | a49 | SLVR (Both) | 10,11,12 | 0.004 ± 0.005 | 0.95 | -0.946 | 0.931 | 0.9802 |
| pnu_spatial | rd | ERM — added by machine 5, not registered (corner ERM for the location crossover) | 10,11,12 | 0.009 ± 0.015 | 0.02 | -0.011 | 0.925 | 0.9791 |
| pnu_spatial | rd | SLVR (Spatial) | 10,11,12 | 0.276 ± 0.433 | 0.93 | -0.654 | 0.951 | 0.9818 |
| pnu_spatial | rd | SLVR (Spectral) | 10,11,12 | 0.001 ± 0.000 | 0.93 | -0.929 | 0.926 | 0.9764 |
| pnu_spatial | rd | SLVR (Both) | 10,11,12 | 0.082 ± 0.132 | 0.95 | -0.868 | 0.941 | 0.9838 |
| pnu_spectral | a49 | ERM | 10,11,12 | 0.593 ± 0.066 | 0.70 | -0.107 | 0.920 | 0.9676 |
| pnu_spectral | a49 | SLVR (Spatial) | 10,11,12 | 0.460 ± 0.028 | 0.92 | -0.460 | 0.913 | 0.9720 |
| pnu_spectral | a49 | SLVR (Spectral) | 10,11,12 | 0.582 ± 0.004 | 0.97 | -0.388 | 0.917 | 0.9640 |
| pnu_spectral | a49 | SLVR (Both) | 10,11 | 0.516 ± 0.011 | 0.91 | -0.394 | 0.912 | 0.9676 |
| pnu_spectral | a52 | SLVR (Spectral) | 10 | 0.537 | 0.97 | -0.433 | 0.915 | 0.9638 |
| pnu_spectral | rd | SLVR (Spatial) | 10,11,12 | 0.472 ± 0.031 | 0.92 | -0.448 | 0.902 | 0.9704 |
| pnu_spectral | rd | SLVR (Spectral) | 10,11,12 | 0.706 ± 0.031 | 0.97 | -0.264 | 0.935 | 0.9770 |
| pnu_spectral | rd | SLVR (Both) | 10,11,12 | 0.650 ± 0.026 | 0.91 | -0.260 | 0.914 | 0.9722 |

## Configurations

- **rd**: released defaults (A57: port.patch only; patch 7, K 1/128 / 1/128, alpha 0.5, 15 epochs)
- **a49**: released algorithm, paper settings (A49: patch 14, K 1/128 / 1/256, beta 0.95, 20 epochs)
- **a52**: paper-version cleaning (A52: class-mean top-k union masked identically on every image; A49 settings)

## Skipped / failed runs (A59, A60)

- none recorded by the queue (see STATUS for runs not in the order)
