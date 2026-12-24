# A84 — full tables

Every row is "*". Made by `cm_tables.py` from the committed aggregates. T4-bal (T4 with other settings) does not count as a method. "Winner" is the highest estimate; most differences are small, so read the interval too.

## 1. AUROC and nine-class measures: every set and test

| Set | Test | Measure | T5 | T4 | Reweighting | Best other | Winner | T5 − best comparator [95 %] |
|---|---|---|---|---|---|---|---|---|
| ISIC 2018 traps | mean of five splits | AUROC | 0.837 | 0.689 | 0.815 | 0.686 (N1) | T5 | +0.022 [+0.006, +0.038] |
| ISIC 2019 traps, bias 1 | mean of five splits | AUROC | 0.800 | 0.724 | 0.746 | 0.726 (N1) | T5 | +0.053 [+0.046, +0.061] |
| BCN20000 | unmodified | AUROC | 0.881 | 0.880 | – | 0.882 (T3) | T3 | −0.001 [−0.006, +0.004] |
| BCN20000 | disc inside | AUROC | 0.881 | 0.881 | – | 0.882 (T3) | T3 | −0.001 [−0.006, +0.003] |
| BCN20000 | disc outside | AUROC | 0.881 | 0.880 | – | 0.882 (T3) | T3 | −0.000 [−0.005, +0.004] |
| BCN20000 | worse disc position | AUROC | 0.881 | 0.880 | – | 0.882 (T3) | T3 | −0.001 [−0.005, +0.004] |
| PAD-UFES-20 | unmodified | AUROC | 0.907 | 0.915 | – | 0.917 (T3) | T3 | −0.010 [−0.021, +0.003] |
| PAD-UFES-20 | disc inside | AUROC | 0.907 | 0.914 | – | 0.915 (T3) | T3 | −0.008 [−0.019, +0.004] |
| PAD-UFES-20 | disc outside | AUROC | 0.907 | 0.916 | – | 0.917 (T3) | T3 | −0.010 [−0.022, +0.003] |
| PAD-UFES-20 | worse disc position | AUROC | 0.907 | 0.914 | – | 0.915 (T3) | T3 | −0.008 [−0.020, +0.004] |
| HAM10000 | unmodified | AUROC | 0.961 | 0.962 | – | 0.962 (T3) | T3 | −0.001 [−0.004, +0.002] |
| HAM10000 | disc inside | AUROC | 0.960 | 0.961 | – | 0.961 (T3) | T3 | −0.002 [−0.005, +0.001] |
| HAM10000 | disc outside | AUROC | 0.961 | 0.961 | – | 0.961 (T3) | T4 | −0.001 [−0.004, +0.003] |
| HAM10000 | worse disc position | AUROC | 0.960 | 0.961 | – | 0.961 (T3) | T3 | −0.002 [−0.005, +0.002] |
| HIBA | unmodified | AUROC | 0.901 | 0.900 | – | 0.904 (A1-out) | A1-out | −0.003 [−0.024, +0.019] |
| HIBA | disc inside | AUROC | 0.902 | 0.901 | – | 0.904 (A1-out) | A1-out | −0.002 [−0.025, +0.019] |
| HIBA | disc outside | AUROC | 0.901 | 0.901 | – | 0.904 (A1-out) | A1-out | −0.002 [−0.024, +0.019] |
| HIBA | worse disc position | AUROC | 0.901 | 0.901 | – | 0.904 (A1-out) | A1-out | −0.002 [−0.023, +0.020] |
| ISIC 2019 natural hair | trained with hair inside, correlated, hair inside | AUROC | 0.926 | 0.940 | – | 0.954 (N0) | N0 | −0.028 [−0.035, −0.021] |
| ISIC 2019 natural hair | trained with hair inside, correlated, hair outside | AUROC | 0.693 | 0.736 | – | 0.811 (N0) | N0 | −0.117 [−0.142, −0.093] |
| ISIC 2019 natural hair | trained with hair inside, reversed, hair inside | AUROC | 0.633 | 0.644 | – | 0.497 (N0) | T4 | −0.011 [−0.031, +0.008] |
| ISIC 2019 natural hair | trained with hair inside, reversed, hair outside | AUROC | 0.780 | 0.770 | – | 0.799 (M0) | M0 | −0.019 [−0.046, +0.008] |
| ISIC 2019 natural hair | trained with hair inside, unmodified, no hair | AUROC | 0.750 | 0.760 | – | 0.736 (M0) | T4 | −0.009 [−0.022, +0.004] |
| ISIC 2019 natural hair | trained with hair outside, correlated, hair inside | AUROC | 0.746 | 0.781 | – | 0.865 (N0) | N0 | −0.119 [−0.136, −0.103] |
| ISIC 2019 natural hair | trained with hair outside, correlated, hair outside | AUROC | 0.904 | 0.918 | – | 0.933 (N0) | N0 | −0.030 [−0.044, −0.016] |
| ISIC 2019 natural hair | trained with hair outside, reversed, hair inside | AUROC | 0.739 | 0.753 | – | 0.746 (M0) | T4 | −0.014 [−0.037, +0.009] |
| ISIC 2019 natural hair | trained with hair outside, reversed, hair outside | AUROC | 0.501 | 0.486 | – | 0.549 (M0) | M0 | −0.048 [−0.081, −0.017] |
| ISIC 2019 natural hair | trained with hair outside, unmodified, no hair | AUROC | 0.638 | 0.647 | – | 0.631 (N0) | T4 | −0.009 [−0.028, +0.010] |
| BCN20000, nine diagnoses | unmodified, released split | accuracy | 0.857 | 0.857 | – | 0.850 (WZ) | T5 | +0.000 [−0.006, +0.006] |
| BCN20000, nine diagnoses | unmodified, released split | balanced_accuracy | 0.774 | 0.777 | – | 0.786 (v7L) | v7L | −0.011 [−0.057, +0.035] |
| BCN20000, nine diagnoses | unmodified, released split | weighted_f1 | 0.856 | 0.856 | – | 0.850 (WZ) | T5 | +0.000 [−0.006, +0.006] |
| BCN20000, nine diagnoses | unmodified, released split | macro_f1 | 0.804 | 0.804 | – | 0.789 (WZ) | T5 | +0.000 [−0.009, +0.009] |
| BCN20000, nine diagnoses | unmodified, mean of five lesion-disjoint splits | accuracy | 0.693 | 0.691 | – | 0.693 (WZ) | WZ | −0.000 [−0.006, +0.006] |
| BCN20000, nine diagnoses | unmodified, mean of five lesion-disjoint splits | balanced_accuracy | 0.417 | 0.433 | – | 0.530 (v7L) | v7L | −0.113 [−0.192, −0.037] |
| BCN20000, nine diagnoses | unmodified, mean of five lesion-disjoint splits | weighted_f1 | 0.677 | 0.677 | – | 0.679 (WZ) | WZ | −0.002 [−0.008, +0.005] |
| BCN20000, nine diagnoses | unmodified, mean of five lesion-disjoint splits | macro_f1 | 0.441 | 0.461 | – | 0.495 (v7L) | v7L | −0.053 [−0.118, +0.014] |
| BCN20000, nine diagnoses | disc inside, mean of five lesion-disjoint splits | accuracy | 0.688 | 0.684 | – | 0.666 (WZ) | T5 | +0.003 [−0.007, +0.012] |
| BCN20000, nine diagnoses | disc inside, mean of five lesion-disjoint splits | balanced_accuracy | 0.422 | 0.427 | – | 0.416 (WZ) | T4-9-Z | −0.005 [−0.070, +0.038] |
| BCN20000, nine diagnoses | disc inside, mean of five lesion-disjoint splits | weighted_f1 | 0.672 | 0.670 | – | 0.643 (WZ) | T5 | +0.002 [−0.012, +0.014] |
| BCN20000, nine diagnoses | disc inside, mean of five lesion-disjoint splits | macro_f1 | 0.449 | 0.455 | – | 0.413 (WZ) | T4-9-Z | −0.006 [−0.076, +0.044] |
| BCN20000, nine diagnoses | disc outside, mean of five lesion-disjoint splits | accuracy | 0.692 | 0.689 | – | 0.681 (WZ) | T5 | +0.003 [−0.006, +0.011] |
| BCN20000, nine diagnoses | disc outside, mean of five lesion-disjoint splits | balanced_accuracy | 0.422 | 0.426 | – | 0.422 (WZ) | T4-9-Z | −0.004 [−0.061, +0.030] |
| BCN20000, nine diagnoses | disc outside, mean of five lesion-disjoint splits | weighted_f1 | 0.676 | 0.674 | – | 0.662 (WZ) | T5 | +0.002 [−0.008, +0.011] |
| BCN20000, nine diagnoses | disc outside, mean of five lesion-disjoint splits | macro_f1 | 0.446 | 0.453 | – | 0.447 (WZ) | T4-9-Z | −0.007 [−0.065, +0.029] |
| ISIC 2019 traps, bias 0.9 | mean of splits 2 to 5 | AUROC | 0.844 | 0.802 | 0.813 | – | T5 | +0.031 [+0.025, +0.038] |

## 2. Every contrast of T5

| Set | Contrast | Measure | Estimate | 95 % interval | Kind |
|---|---|---|---|---|---|
| ISIC 2018 traps | T5 - T4, mean of five splits | AUROC | +0.148 | [+0.115, +0.181] | primary |
| ISIC 2018 traps | T5 - RW-all, mean of five splits | AUROC | +0.022 | [+0.006, +0.038] | primary |
| ISIC 2018 traps | T5 - T4-bal, mean of five splits | AUROC | +0.211 | [+0.180, +0.242] | contrast |
| ISIC 2018 traps | T5 - N1, mean of five splits | AUROC | +0.151 | [+0.118, +0.184] | contrast |
| ISIC 2018 traps | T5 - N0, mean of five splits | AUROC | +0.381 | [+0.345, +0.417] | contrast |
| ISIC 2018 traps | T5 - CPT, mean of five splits | AUROC | +0.214 | [+0.185, +0.241] | contrast |
| ISIC 2018 traps | T5 - CBDebug, mean of five splits | AUROC | +0.339 | [+0.295, +0.382] | contrast |
| ISIC 2019 traps, bias 1 | T5 - T4, mean of five splits | AUROC | +0.075 | [+0.066, +0.085] | primary |
| ISIC 2019 traps, bias 1 | T5 - RW-all, mean of five splits | AUROC | +0.053 | [+0.046, +0.061] | primary |
| ISIC 2019 traps, bias 1 | T5 - T4-bal, mean of five splits | AUROC | +0.072 | [+0.063, +0.082] | contrast |
| ISIC 2019 traps, bias 1 | T5 - N1, mean of five splits | AUROC | +0.074 | [+0.064, +0.084] | contrast |
| ISIC 2019 traps, bias 1 | T5 - N0, mean of five splits | AUROC | +0.229 | [+0.216, +0.242] | contrast |
| BCN20000 | T5 - T4, unmodified | AUROC | +0.001 | [−0.005, +0.007] | no loss |
| BCN20000 | T5 - T3, unmodified | AUROC | −0.001 | [−0.006, +0.004] | contrast |
| BCN20000 | T5 - T4, disc inside | AUROC | +0.000 | [−0.006, +0.006] | contrast |
| BCN20000 | T5 - T3, disc inside | AUROC | −0.001 | [−0.006, +0.003] | contrast |
| BCN20000 | T5 - T4, disc outside | AUROC | +0.001 | [−0.005, +0.007] | contrast |
| BCN20000 | T5 - T3, disc outside | AUROC | −0.000 | [−0.005, +0.004] | contrast |
| BCN20000 | T5 - T4, worse disc position | AUROC | +0.001 | [−0.005, +0.007] | no loss |
| BCN20000 | T5 - T3, worse disc position | AUROC | −0.001 | [−0.005, +0.004] | contrast |
| BCN20000 | T5 - T4, location loss (outside - inside) | AUROC | +0.001 | [+0.000, +0.002] | contrast |
| BCN20000 | T5 - T3, location loss (outside - inside) | AUROC | +0.001 | [+0.000, +0.002] | contrast |
| PAD-UFES-20 | T5 - T4, unmodified | AUROC | −0.008 | [−0.020, +0.004] | no loss |
| PAD-UFES-20 | T5 - T3, unmodified | AUROC | −0.010 | [−0.021, +0.003] | contrast |
| PAD-UFES-20 | T5 - T4, disc inside | AUROC | −0.007 | [−0.018, +0.004] | contrast |
| PAD-UFES-20 | T5 - T3, disc inside | AUROC | −0.008 | [−0.019, +0.004] | contrast |
| PAD-UFES-20 | T5 - T4, disc outside | AUROC | −0.009 | [−0.021, +0.003] | contrast |
| PAD-UFES-20 | T5 - T3, disc outside | AUROC | −0.010 | [−0.022, +0.003] | contrast |
| PAD-UFES-20 | T5 - T4, worse disc position | AUROC | −0.007 | [−0.019, +0.004] | no loss |
| PAD-UFES-20 | T5 - T3, worse disc position | AUROC | −0.008 | [−0.020, +0.004] | contrast |
| PAD-UFES-20 | T5 - T4, location loss (outside - inside) | AUROC | −0.002 | [−0.007, +0.003] | contrast |
| PAD-UFES-20 | T5 - T3, location loss (outside - inside) | AUROC | −0.002 | [−0.007, +0.004] | contrast |
| HAM10000 | T5 - T4, unmodified | AUROC | −0.001 | [−0.004, +0.002] | no loss |
| HAM10000 | T5 - T3, unmodified | AUROC | −0.001 | [−0.004, +0.002] | contrast |
| HAM10000 | T5 - T4, disc inside | AUROC | −0.002 | [−0.005, +0.002] | contrast |
| HAM10000 | T5 - T3, disc inside | AUROC | −0.002 | [−0.005, +0.001] | contrast |
| HAM10000 | T5 - T4, disc outside | AUROC | −0.001 | [−0.004, +0.003] | contrast |
| HAM10000 | T5 - T3, disc outside | AUROC | −0.000 | [−0.004, +0.003] | contrast |
| HAM10000 | T5 - T4, worse disc position | AUROC | −0.002 | [−0.005, +0.002] | no loss |
| HAM10000 | T5 - T3, worse disc position | AUROC | −0.002 | [−0.005, +0.002] | contrast |
| HAM10000 | T5 - T4, location loss (outside - inside) | AUROC | +0.001 | [−0.000, +0.002] | contrast |
| HAM10000 | T5 - T3, location loss (outside - inside) | AUROC | +0.001 | [+0.000, +0.003] | contrast |
| HIBA | T5 - T4, unmodified | AUROC | +0.001 | [−0.007, +0.009] | no loss |
| HIBA | T5 - A1-in, unmodified | AUROC | +0.017 | [−0.008, +0.045] | contrast |
| HIBA | T5 - A1-out, unmodified | AUROC | −0.003 | [−0.024, +0.019] | contrast |
| HIBA | T5 - P-3v, unmodified | AUROC | +0.021 | [+0.005, +0.037] | contrast |
| HIBA | T5 - P-clean, unmodified | AUROC | +0.023 | [+0.007, +0.040] | contrast |
| HIBA | T5 - P-in, unmodified | AUROC | +0.028 | [+0.009, +0.050] | contrast |
| HIBA | T5 - P-out, unmodified | AUROC | +0.023 | [+0.007, +0.040] | contrast |
| HIBA | T5 - T4, disc inside | AUROC | +0.001 | [−0.007, +0.008] | contrast |
| HIBA | T5 - A1-in, disc inside | AUROC | +0.435 | [+0.385, +0.491] | contrast |
| HIBA | T5 - A1-out, disc inside | AUROC | −0.002 | [−0.025, +0.019] | contrast |
| HIBA | T5 - P-3v, disc inside | AUROC | +0.015 | [−0.001, +0.031] | contrast |
| HIBA | T5 - P-clean, disc inside | AUROC | +0.013 | [−0.003, +0.030] | contrast |
| HIBA | T5 - P-in, disc inside | AUROC | +0.359 | [+0.317, +0.409] | contrast |
| HIBA | T5 - P-out, disc inside | AUROC | +0.128 | [+0.105, +0.159] | contrast |
| HIBA | T5 - T4, disc outside | AUROC | +0.001 | [−0.007, +0.009] | contrast |
| HIBA | T5 - A1-in, disc outside | AUROC | +0.018 | [−0.008, +0.046] | contrast |
| HIBA | T5 - A1-out, disc outside | AUROC | −0.002 | [−0.024, +0.019] | contrast |
| HIBA | T5 - P-3v, disc outside | AUROC | +0.023 | [+0.007, +0.039] | contrast |
| HIBA | T5 - P-clean, disc outside | AUROC | +0.029 | [+0.012, +0.047] | contrast |
| HIBA | T5 - P-in, disc outside | AUROC | +0.202 | [+0.171, +0.240] | contrast |
| HIBA | T5 - P-out, disc outside | AUROC | +0.136 | [+0.112, +0.166] | contrast |
| HIBA | T5 - T4, worse disc position | AUROC | +0.001 | [−0.007, +0.009] | no loss |
| HIBA | T5 - A1-in, worse disc position | AUROC | +0.435 | [+0.385, +0.490] | contrast |
| HIBA | T5 - A1-out, worse disc position | AUROC | −0.002 | [−0.023, +0.020] | contrast |
| HIBA | T5 - P-3v, worse disc position | AUROC | +0.023 | [+0.006, +0.039] | contrast |
| HIBA | T5 - P-clean, worse disc position | AUROC | +0.029 | [+0.012, +0.047] | contrast |
| HIBA | T5 - P-in, worse disc position | AUROC | +0.359 | [+0.316, +0.409] | contrast |
| HIBA | T5 - P-out, worse disc position | AUROC | +0.136 | [+0.112, +0.166] | contrast |
| HIBA | T5 - T4, location loss (outside - inside) | AUROC | +0.000 | [−0.002, +0.003] | contrast |
| HIBA | T5 - A1-in, location loss (outside - inside) | AUROC | −0.417 | [−0.464, −0.375] | contrast |
| HIBA | T5 - A1-out, location loss (outside - inside) | AUROC | −0.000 | [−0.005, +0.005] | contrast |
| HIBA | T5 - P-3v, location loss (outside - inside) | AUROC | +0.008 | [+0.004, +0.013] | contrast |
| HIBA | T5 - P-clean, location loss (outside - inside) | AUROC | +0.016 | [+0.009, +0.024] | contrast |
| HIBA | T5 - P-in, location loss (outside - inside) | AUROC | −0.157 | [−0.186, −0.131] | contrast |
| HIBA | T5 - P-out, location loss (outside - inside) | AUROC | +0.008 | [−0.008, +0.024] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, correlated, hair inside | AUROC | −0.014 | [−0.021, −0.007] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, correlated, hair inside | AUROC | −0.020 | [−0.028, −0.012] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, correlated, hair inside | AUROC | −0.028 | [−0.035, −0.021] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, correlated, hair outside | AUROC | −0.043 | [−0.072, −0.014] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, correlated, hair outside | AUROC | +0.025 | [−0.007, +0.059] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, correlated, hair outside | AUROC | −0.117 | [−0.142, −0.093] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, reversed, hair inside | AUROC | −0.011 | [−0.031, +0.008] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, reversed, hair inside | AUROC | +0.144 | [+0.118, +0.168] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, reversed, hair inside | AUROC | +0.136 | [+0.116, +0.156] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, reversed, hair outside | AUROC | +0.010 | [−0.011, +0.032] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, reversed, hair outside | AUROC | −0.019 | [−0.046, +0.008] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, reversed, hair outside | AUROC | +0.138 | [+0.115, +0.163] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, unmodified, no hair | AUROC | −0.009 | [−0.022, +0.004] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, unmodified, no hair | AUROC | +0.014 | [−0.001, +0.030] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, unmodified, no hair | AUROC | +0.028 | [+0.014, +0.041] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair inside, location loss (outside - inside) | AUROC | +0.021 | [+0.002, +0.041] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair inside, location loss (outside - inside) | AUROC | −0.163 | [−0.188, −0.137] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair inside, location loss (outside - inside) | AUROC | +0.001 | [−0.021, +0.027] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, correlated, hair inside | AUROC | −0.035 | [−0.053, −0.017] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, correlated, hair inside | AUROC | +0.030 | [+0.011, +0.048] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, correlated, hair inside | AUROC | −0.119 | [−0.136, −0.103] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, correlated, hair outside | AUROC | −0.014 | [−0.032, +0.003] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, correlated, hair outside | AUROC | +0.011 | [−0.009, +0.031] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, correlated, hair outside | AUROC | −0.030 | [−0.044, −0.016] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, reversed, hair inside | AUROC | −0.014 | [−0.037, +0.009] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, reversed, hair inside | AUROC | −0.007 | [−0.032, +0.018] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, reversed, hair inside | AUROC | +0.145 | [+0.122, +0.169] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, reversed, hair outside | AUROC | +0.015 | [−0.013, +0.042] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, reversed, hair outside | AUROC | −0.048 | [−0.081, −0.017] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, reversed, hair outside | AUROC | +0.130 | [+0.104, +0.155] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, unmodified, no hair | AUROC | −0.009 | [−0.028, +0.010] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, unmodified, no hair | AUROC | +0.015 | [−0.005, +0.034] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, unmodified, no hair | AUROC | +0.007 | [−0.012, +0.025] | contrast |
| ISIC 2019 natural hair | T5 - T4, trained with hair outside, location loss (outside - inside) | AUROC | +0.029 | [+0.005, +0.053] | contrast |
| ISIC 2019 natural hair | T5 - M0, trained with hair outside, location loss (outside - inside) | AUROC | −0.041 | [−0.070, −0.013] | contrast |
| ISIC 2019 natural hair | T5 - N0, trained with hair outside, location loss (outside - inside) | AUROC | −0.016 | [−0.043, +0.011] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, released split | accuracy | +0.000 | [−0.006, +0.006] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, released split | accuracy | +0.007 | [−0.004, +0.019] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, released split | accuracy | +0.089 | [+0.066, +0.111] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, released split | accuracy | +0.045 | [+0.024, +0.066] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, released split | balanced_accuracy | −0.003 | [−0.013, +0.007] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, released split | balanced_accuracy | +0.006 | [−0.029, +0.050] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, released split | balanced_accuracy | +0.116 | [+0.059, +0.174] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, released split | balanced_accuracy | −0.011 | [−0.057, +0.035] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, released split | weighted_f1 | +0.000 | [−0.006, +0.006] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, released split | weighted_f1 | +0.006 | [−0.005, +0.018] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, released split | weighted_f1 | +0.092 | [+0.068, +0.115] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, released split | weighted_f1 | +0.042 | [+0.021, +0.062] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, released split | macro_f1 | +0.000 | [−0.009, +0.009] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, released split | macro_f1 | +0.015 | [−0.013, +0.049] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, released split | macro_f1 | +0.117 | [+0.066, +0.170] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, released split | macro_f1 | +0.037 | [−0.008, +0.083] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, mean of five lesion-disjoint splits | accuracy | +0.002 | [−0.005, +0.009] | no loss |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, mean of five lesion-disjoint splits | accuracy | −0.000 | [−0.006, +0.006] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, mean of five lesion-disjoint splits | accuracy | +0.030 | [+0.016, +0.045] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, mean of five lesion-disjoint splits | accuracy | +0.042 | [+0.016, +0.063] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, mean of five lesion-disjoint splits | balanced_accuracy | −0.016 | [−0.073, +0.014] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, mean of five lesion-disjoint splits | balanced_accuracy | −0.011 | [−0.030, +0.005] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, mean of five lesion-disjoint splits | balanced_accuracy | +0.005 | [−0.052, +0.040] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, mean of five lesion-disjoint splits | balanced_accuracy | −0.113 | [−0.192, −0.037] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, mean of five lesion-disjoint splits | weighted_f1 | +0.000 | [−0.009, +0.007] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, mean of five lesion-disjoint splits | weighted_f1 | −0.002 | [−0.008, +0.005] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, mean of five lesion-disjoint splits | weighted_f1 | +0.027 | [+0.009, +0.043] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, mean of five lesion-disjoint splits | weighted_f1 | +0.016 | [−0.011, +0.036] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, unmodified, mean of five lesion-disjoint splits | macro_f1 | −0.020 | [−0.076, +0.012] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, unmodified, mean of five lesion-disjoint splits | macro_f1 | −0.013 | [−0.033, +0.006] | contrast |
| BCN20000, nine diagnoses | T5-9 - PanDerm (R0), unmodified, mean of five lesion-disjoint splits | macro_f1 | +0.007 | [−0.047, +0.048] | contrast |
| BCN20000, nine diagnoses | T5-9 - v7L, unmodified, mean of five lesion-disjoint splits | macro_f1 | −0.053 | [−0.118, +0.014] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc inside, mean of five lesion-disjoint splits | accuracy | +0.003 | [−0.007, +0.012] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc inside, mean of five lesion-disjoint splits | accuracy | +0.022 | [−0.002, +0.046] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc inside, mean of five lesion-disjoint splits | balanced_accuracy | −0.005 | [−0.070, +0.038] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc inside, mean of five lesion-disjoint splits | balanced_accuracy | +0.006 | [−0.031, +0.040] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc inside, mean of five lesion-disjoint splits | weighted_f1 | +0.002 | [−0.012, +0.014] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc inside, mean of five lesion-disjoint splits | weighted_f1 | +0.028 | [+0.005, +0.052] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc inside, mean of five lesion-disjoint splits | macro_f1 | −0.006 | [−0.076, +0.044] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc inside, mean of five lesion-disjoint splits | macro_f1 | +0.036 | [−0.003, +0.077] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc outside, mean of five lesion-disjoint splits | accuracy | +0.003 | [−0.006, +0.011] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc outside, mean of five lesion-disjoint splits | accuracy | +0.010 | [−0.004, +0.025] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc outside, mean of five lesion-disjoint splits | balanced_accuracy | −0.004 | [−0.061, +0.030] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc outside, mean of five lesion-disjoint splits | balanced_accuracy | +0.000 | [−0.025, +0.024] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc outside, mean of five lesion-disjoint splits | weighted_f1 | +0.002 | [−0.008, +0.011] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc outside, mean of five lesion-disjoint splits | weighted_f1 | +0.014 | [−0.000, +0.029] | contrast |
| BCN20000, nine diagnoses | T5-9 - T4-9-Z, disc outside, mean of five lesion-disjoint splits | macro_f1 | −0.007 | [−0.065, +0.029] | contrast |
| BCN20000, nine diagnoses | T5-9 - WZ, disc outside, mean of five lesion-disjoint splits | macro_f1 | −0.001 | [−0.027, +0.031] | contrast |
| ISIC 2019 traps, bias 0.9 | T5 - T4, mean of splits 2 to 5 | AUROC | +0.042 | [+0.035, +0.050] | contrast |
| ISIC 2019 traps, bias 0.9 | T5 - RW-all, mean of splits 2 to 5 | AUROC | +0.031 | [+0.025, +0.038] | contrast |

## 3. Refits of T3 and T4 against their recorded AUROC

| Set | Classifier and test | Recorded | Refit | Difference | Result |
|---|---|---|---|---|---|
| BCN20000 | T3, unmodified | 0.8834 | 0.8823 | −0.0010 | within 0.01 |
| BCN20000 | T3, disc inside | 0.8836 | 0.8825 | −0.0011 | within 0.01 |
| BCN20000 | T3, disc outside | 0.8828 | 0.8816 | −0.0011 | within 0.01 |
| BCN20000 | T4, unmodified | 0.8811 | 0.8801 | −0.0010 | within 0.01 |
| BCN20000 | T4, disc inside | 0.8817 | 0.8806 | −0.0011 | within 0.01 |
| BCN20000 | T4, disc outside | 0.8812 | 0.8799 | −0.0013 | within 0.01 |
| PAD-UFES-20 | T3, unmodified | 0.9178 | 0.9165 | −0.0012 | within 0.01 |
| PAD-UFES-20 | T3, disc inside | 0.9148 | 0.9150 | +0.0002 | within 0.01 |
| PAD-UFES-20 | T3, disc outside | 0.9180 | 0.9166 | −0.0014 | within 0.01 |
| PAD-UFES-20 | T4, unmodified | 0.9168 | 0.9154 | −0.0015 | within 0.01 |
| PAD-UFES-20 | T4, disc inside | 0.9149 | 0.9142 | −0.0008 | within 0.01 |
| PAD-UFES-20 | T4, disc outside | 0.9194 | 0.9163 | −0.0030 | within 0.01 |
| HAM10000 | T3, unmodified | 0.9616 | 0.9616 | −0.0000 | within 0.01 |
| HAM10000 | T3, disc inside | 0.9614 | 0.9614 | −0.0000 | within 0.01 |
| HAM10000 | T3, disc outside | 0.9612 | 0.9612 | −0.0000 | within 0.01 |
| HAM10000 | T4, unmodified | 0.9615 | 0.9615 | −0.0000 | within 0.01 |
| HAM10000 | T4, disc inside | 0.9612 | 0.9612 | −0.0000 | within 0.01 |
| HAM10000 | T4, disc outside | 0.9613 | 0.9613 | −0.0000 | within 0.01 |

## 4. Accuracy, balanced accuracy, sensitivity and specificity

At threshold 0.5 and at each classifier's own validation threshold. Only classifiers with committed validation scores are included. Intervals of every classifier are in `measures.csv`.

| Set | Trained with | Test | Threshold | Measure | T5 | T4 | Reweighting | Best other | Winner |
|---|---|---|---|---|---|---|---|---|---|
| ISIC 2018 traps | – | reversed test | 0.5 | accuracy | 0.828 | 0.752 | 0.825 | 0.531 (CPT variant P (mean of three seeds)) | T5 |
| ISIC 2018 traps | – | reversed test | 0.5 | balanced accuracy | 0.600 | 0.546 | 0.601 | 0.575 (CPT variant P (mean of three seeds)) | RW-all |
| ISIC 2018 traps | – | reversed test | 0.5 | sensitivity | 0.215 | 0.201 | 0.223 | 0.649 (CPT variant P (mean of three seeds)) | CPT variant P |
| ISIC 2018 traps | – | reversed test | 0.5 | specificity | 0.984 | 0.892 | 0.978 | 0.501 (CPT variant P (mean of three seeds)) | T5 |
| ISIC 2018 traps | – | reversed test | validation | accuracy | 0.693 | 0.623 | 0.752 | 0.589 (CPT variant P (mean of three seeds)) | RW-all |
| ISIC 2018 traps | – | reversed test | validation | balanced accuracy | 0.739 | 0.629 | 0.719 | 0.600 (CPT variant C (mean of three seeds)) | T5 |
| ISIC 2018 traps | – | reversed test | validation | sensitivity | 0.817 | 0.639 | 0.663 | 0.728 (CPT variant C (mean of three seeds)) | T5 |
| ISIC 2018 traps | – | reversed test | validation | specificity | 0.661 | 0.620 | 0.775 | 0.596 (CPT variant P (mean of three seeds)) | RW-all |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | 0.5 | accuracy | 0.843 | 0.746 | 0.793 | 0.740 (N1) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | 0.5 | balanced accuracy | 0.692 | 0.629 | 0.670 | 0.638 (T2) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | 0.5 | sensitivity | 0.454 | 0.446 | 0.478 | 0.485 (T2) | T2 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | 0.5 | specificity | 0.930 | 0.813 | 0.863 | 0.798 (N1) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | validation | accuracy | 0.709 | 0.634 | 0.653 | 0.665 (T2) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | validation | balanced accuracy | 0.718 | 0.656 | 0.669 | 0.655 (N1) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | validation | sensitivity | 0.732 | 0.689 | 0.692 | 0.673 (N1) | T5 |
| ISIC 2019 traps, bias 1 | – | reversed test of the same bias | validation | specificity | 0.704 | 0.622 | 0.645 | 0.672 (T2) | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | 0.5 | accuracy | 0.863 | 0.811 | 0.837 | – | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | 0.5 | balanced accuracy | 0.707 | 0.685 | 0.710 | – | RW-all |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | 0.5 | sensitivity | 0.462 | 0.487 | 0.510 | – | RW-all |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | 0.5 | specificity | 0.952 | 0.883 | 0.910 | – | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | validation | accuracy | 0.759 | 0.733 | 0.709 | – | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | validation | balanced accuracy | 0.757 | 0.717 | 0.726 | – | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | validation | sensitivity | 0.755 | 0.693 | 0.753 | – | T5 |
| ISIC 2019 traps, bias 0.9 | – | reversed test of the same bias | validation | specificity | 0.760 | 0.742 | 0.699 | – | T5 |
| HIBA | – | unmodified | 0.5 | accuracy | 0.894 | 0.891 | – | 0.890 (A1-out (disc outside)) | T5 |
| HIBA | – | unmodified | 0.5 | balanced accuracy | 0.723 | 0.714 | – | 0.714 (A1-out (disc outside)) | T5 |
| HIBA | – | unmodified | 0.5 | sensitivity | 0.472 | 0.456 | – | 0.456 (A1-out (disc outside)) | T5 |
| HIBA | – | unmodified | 0.5 | specificity | 0.974 | 0.972 | – | 0.995 (A1-in (disc inside)) | A1-in |
| HIBA | – | unmodified | validation | accuracy | 0.841 | 0.831 | – | 0.876 (T0 (disc, position random per image)) | T0 |
| HIBA | – | unmodified | validation | balanced accuracy | 0.832 | 0.811 | – | 0.817 (A1-out (disc outside)) | T5 |
| HIBA | – | unmodified | validation | sensitivity | 0.818 | 0.782 | – | 0.797 (A1-out (disc outside)) | T5 |
| HIBA | – | unmodified | validation | specificity | 0.845 | 0.839 | – | 0.954 (A1-in (disc inside)) | A1-in |
| HIBA | – | disc inside | 0.5 | accuracy | 0.894 | 0.892 | – | 0.897 (A1-out (disc outside)) | A1-out |
| HIBA | – | disc inside | 0.5 | balanced accuracy | 0.723 | 0.717 | – | 0.716 (A1-out (disc outside)) | T5 |
| HIBA | – | disc inside | 0.5 | sensitivity | 0.472 | 0.462 | – | 0.451 (A1-out (disc outside)) | T5 |
| HIBA | – | disc inside | 0.5 | specificity | 0.974 | 0.973 | – | 0.981 (A1-out (disc outside)) | A1-out |
| HIBA | – | disc inside | validation | accuracy | 0.842 | 0.841 | – | 0.847 (A1-out (disc outside)) | A1-out |
| HIBA | – | disc inside | validation | balanced accuracy | 0.830 | 0.817 | – | 0.826 (A1-out (disc outside)) | T5 |
| HIBA | – | disc inside | validation | sensitivity | 0.813 | 0.782 | – | 0.797 (A1-out (disc outside)) | T5 |
| HIBA | – | disc inside | validation | specificity | 0.847 | 0.851 | – | 0.856 (A1-out (disc outside)) | A1-out |
| HIBA | – | disc outside | 0.5 | accuracy | 0.896 | 0.891 | – | 0.890 (A1-out (disc outside)) | T5 |
| HIBA | – | disc outside | 0.5 | balanced accuracy | 0.726 | 0.714 | – | 0.714 (A1-out (disc outside)) | T5 |
| HIBA | – | disc outside | 0.5 | sensitivity | 0.477 | 0.456 | – | 0.456 (A1-out (disc outside)) | T5 |
| HIBA | – | disc outside | 0.5 | specificity | 0.975 | 0.972 | – | 0.995 (A1-in (disc inside)) | A1-in |
| HIBA | – | disc outside | validation | accuracy | 0.838 | 0.829 | – | 0.868 (A1-in (disc inside)) | A1-in |
| HIBA | – | disc outside | validation | balanced accuracy | 0.830 | 0.812 | – | 0.817 (A1-out (disc outside)) | T5 |
| HIBA | – | disc outside | validation | sensitivity | 0.818 | 0.787 | – | 0.797 (A1-out (disc outside)) | T5 |
| HIBA | – | disc outside | validation | specificity | 0.842 | 0.836 | – | 0.954 (A1-in (disc inside)) | A1-in |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | 0.5 | accuracy | 0.734 | 0.808 | – | 0.830 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | 0.5 | accuracy | 0.559 | 0.609 | – | 0.641 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | 0.5 | balanced accuracy | 0.714 | 0.795 | – | 0.819 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | 0.5 | balanced accuracy | 0.524 | 0.579 | – | 0.613 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | 0.5 | sensitivity | 0.441 | 0.614 | – | 0.657 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | 0.5 | sensitivity | 0.055 | 0.173 | – | 0.236 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | 0.5 | specificity | 0.987 | 0.976 | – | 0.980 (N0) | T5 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | 0.5 | specificity | 0.993 | 0.985 | – | 0.991 (N0) | T5 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | validation | accuracy | 0.850 | 0.872 | – | 0.887 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | validation | accuracy | 0.651 | 0.694 | – | 0.775 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | validation | balanced accuracy | 0.850 | 0.870 | – | 0.885 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | validation | balanced accuracy | 0.632 | 0.680 | – | 0.765 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | validation | sensitivity | 0.845 | 0.841 | – | 0.876 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | validation | sensitivity | 0.362 | 0.476 | – | 0.633 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair inside | validation | specificity | 0.856 | 0.899 | – | 0.895 (N0) | T4 |
| ISIC 2019 natural hair | hair outside | correlated, hair inside | validation | specificity | 0.902 | 0.885 | – | 0.897 (N0) | T5 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | 0.5 | accuracy | 0.879 | 0.879 | – | 0.882 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | 0.5 | accuracy | 0.903 | 0.917 | – | 0.922 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | 0.5 | balanced accuracy | 0.530 | 0.564 | – | 0.566 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | 0.5 | balanced accuracy | 0.642 | 0.745 | – | 0.761 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | 0.5 | sensitivity | 0.068 | 0.145 | – | 0.149 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | 0.5 | sensitivity | 0.298 | 0.516 | – | 0.558 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | 0.5 | specificity | 0.993 | 0.983 | – | 0.989 (M0) | T5 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | 0.5 | specificity | 0.986 | 0.973 | – | 0.978 (N0) | T5 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | validation | accuracy | 0.812 | 0.848 | – | 0.861 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | validation | accuracy | 0.860 | 0.843 | – | 0.859 (N0) | T5 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | validation | balanced accuracy | 0.592 | 0.638 | – | 0.666 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | validation | balanced accuracy | 0.819 | 0.828 | – | 0.855 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | validation | sensitivity | 0.299 | 0.357 | – | 0.406 (N0) | N0 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | validation | sensitivity | 0.764 | 0.809 | – | 0.848 (N0) | N0 |
| ISIC 2019 natural hair | hair inside | correlated, hair outside | validation | specificity | 0.884 | 0.918 | – | 0.932 (M0) | M0 |
| ISIC 2019 natural hair | hair outside | correlated, hair outside | validation | specificity | 0.873 | 0.847 | – | 0.861 (N0) | T5 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | 0.5 | accuracy | 0.828 | 0.821 | – | 0.828 (M1) | M1 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | 0.5 | accuracy | 0.815 | 0.750 | – | 0.812 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | 0.5 | balanced accuracy | 0.556 | 0.586 | – | 0.590 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | 0.5 | balanced accuracy | 0.520 | 0.529 | – | 0.546 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | 0.5 | sensitivity | 0.123 | 0.210 | – | 0.213 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | 0.5 | sensitivity | 0.049 | 0.175 | – | 0.215 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | 0.5 | specificity | 0.990 | 0.962 | – | 0.974 (M1) | T5 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | 0.5 | specificity | 0.991 | 0.882 | – | 0.974 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | validation | accuracy | 0.776 | 0.789 | – | 0.793 (M1) | M1 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | validation | accuracy | 0.738 | 0.652 | – | 0.684 (M0) | T5 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | validation | balanced accuracy | 0.661 | 0.668 | – | 0.666 (M1) | T4 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | validation | balanced accuracy | 0.572 | 0.594 | – | 0.609 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | validation | sensitivity | 0.477 | 0.476 | – | 0.470 (N1) | T5 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | validation | sensitivity | 0.306 | 0.499 | – | 0.534 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | unmodified, no hair | validation | specificity | 0.845 | 0.860 | – | 0.882 (M0) | M0 |
| ISIC 2019 natural hair | hair outside | unmodified, no hair | validation | specificity | 0.838 | 0.689 | – | 0.747 (M0) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | 0.5 | accuracy | 0.890 | 0.873 | – | 0.897 (M1) | M1 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | 0.5 | accuracy | 0.819 | 0.697 | – | 0.806 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | 0.5 | balanced accuracy | 0.556 | 0.582 | – | 0.590 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | 0.5 | balanced accuracy | 0.514 | 0.459 | – | 0.545 (M1) | M1 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | 0.5 | sensitivity | 0.117 | 0.198 | – | 0.207 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | 0.5 | sensitivity | 0.112 | 0.146 | – | 0.219 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | 0.5 | specificity | 0.996 | 0.966 | – | 0.996 (M0) | M0 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | 0.5 | specificity | 0.916 | 0.771 | – | 0.889 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | validation | accuracy | 0.860 | 0.835 | – | 0.895 (M0) | M0 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | validation | accuracy | 0.552 | 0.489 | – | 0.512 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | validation | balanced accuracy | 0.686 | 0.663 | – | 0.681 (M1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | validation | balanced accuracy | 0.503 | 0.494 | – | 0.539 (M1) | M1 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | validation | sensitivity | 0.453 | 0.435 | – | 0.435 (N1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | validation | sensitivity | 0.439 | 0.502 | – | 0.573 (M0) | M0 |
| ISIC 2019 natural hair | hair inside | reversed, hair outside | validation | specificity | 0.920 | 0.891 | – | 0.971 (M0) | M0 |
| ISIC 2019 natural hair | hair outside | reversed, hair outside | validation | specificity | 0.567 | 0.486 | – | 0.505 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | 0.5 | accuracy | 0.873 | 0.800 | – | 0.807 (N1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | 0.5 | accuracy | 0.914 | 0.905 | – | 0.919 (M1) | M1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | 0.5 | balanced accuracy | 0.567 | 0.558 | – | 0.571 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | 0.5 | balanced accuracy | 0.527 | 0.541 | – | 0.570 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | 0.5 | sensitivity | 0.199 | 0.268 | – | 0.288 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | 0.5 | sensitivity | 0.061 | 0.102 | – | 0.165 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | 0.5 | specificity | 0.935 | 0.849 | – | 0.855 (N1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | 0.5 | specificity | 0.993 | 0.980 | – | 0.992 (M1) | T5 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | validation | accuracy | 0.619 | 0.644 | – | 0.648 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | validation | accuracy | 0.871 | 0.826 | – | 0.875 (M1) | M1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | validation | balanced accuracy | 0.602 | 0.589 | – | 0.596 (N1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | validation | balanced accuracy | 0.622 | 0.654 | – | 0.679 (M1) | M1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | validation | sensitivity | 0.583 | 0.523 | – | 0.567 (M1) | T5 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | validation | sensitivity | 0.322 | 0.445 | – | 0.472 (N1) | N1 |
| ISIC 2019 natural hair | hair inside | reversed, hair inside | validation | specificity | 0.622 | 0.655 | – | 0.659 (N1) | N1 |
| ISIC 2019 natural hair | hair outside | reversed, hair inside | validation | specificity | 0.922 | 0.863 | – | 0.916 (M1) | T5 |
| BCN20000 | – | unmodified | 0.5 | accuracy | 0.866 | 0.867 | – | 0.869 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | unmodified | 0.5 | balanced accuracy | 0.775 | 0.770 | – | 0.774 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | unmodified | 0.5 | sensitivity | 0.608 | 0.593 | – | 0.600 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | unmodified | 0.5 | specificity | 0.941 | 0.947 | – | 0.948 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | unmodified | validation | accuracy | 0.803 | 0.805 | – | 0.818 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | unmodified | validation | balanced accuracy | 0.798 | 0.791 | – | 0.794 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | unmodified | validation | sensitivity | 0.787 | 0.764 | – | 0.750 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | unmodified | validation | specificity | 0.808 | 0.817 | – | 0.838 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc inside | 0.5 | accuracy | 0.865 | 0.865 | – | 0.871 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc inside | 0.5 | balanced accuracy | 0.773 | 0.768 | – | 0.774 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc inside | 0.5 | sensitivity | 0.605 | 0.591 | – | 0.598 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc inside | 0.5 | specificity | 0.941 | 0.945 | – | 0.950 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc inside | validation | accuracy | 0.805 | 0.808 | – | 0.818 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc inside | validation | balanced accuracy | 0.798 | 0.792 | – | 0.794 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc inside | validation | sensitivity | 0.786 | 0.763 | – | 0.749 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc inside | validation | specificity | 0.810 | 0.822 | – | 0.838 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc outside | 0.5 | accuracy | 0.866 | 0.866 | – | 0.868 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc outside | 0.5 | balanced accuracy | 0.774 | 0.770 | – | 0.773 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc outside | 0.5 | sensitivity | 0.606 | 0.593 | – | 0.598 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc outside | 0.5 | specificity | 0.942 | 0.946 | – | 0.947 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc outside | validation | accuracy | 0.804 | 0.805 | – | 0.815 (T3 (unmodified + disc inside + disc outside)) | T3 |
| BCN20000 | – | disc outside | validation | balanced accuracy | 0.798 | 0.790 | – | 0.792 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc outside | validation | sensitivity | 0.788 | 0.763 | – | 0.750 (T3 (unmodified + disc inside + disc outside)) | T5 |
| BCN20000 | – | disc outside | validation | specificity | 0.808 | 0.818 | – | 0.834 (T3 (unmodified + disc inside + disc outside)) | T3 |
| PAD-UFES-20 | – | unmodified | 0.5 | accuracy | 0.836 | 0.858 | – | 0.858 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | 0.5 | balanced accuracy | 0.837 | 0.858 | – | 0.858 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | 0.5 | sensitivity | 0.846 | 0.889 | – | 0.889 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | 0.5 | specificity | 0.827 | 0.827 | – | 0.827 (T3 (unmodified + disc inside + disc outside)) | T5 |
| PAD-UFES-20 | – | unmodified | validation | accuracy | 0.827 | 0.855 | – | 0.852 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | validation | balanced accuracy | 0.828 | 0.855 | – | 0.852 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | validation | sensitivity | 0.846 | 0.883 | – | 0.877 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | unmodified | validation | specificity | 0.810 | 0.827 | – | 0.827 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | 0.5 | accuracy | 0.836 | 0.852 | – | 0.852 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | 0.5 | balanced accuracy | 0.837 | 0.852 | – | 0.852 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | 0.5 | sensitivity | 0.846 | 0.889 | – | 0.889 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | 0.5 | specificity | 0.827 | 0.815 | – | 0.815 (T3 (unmodified + disc inside + disc outside)) | T5 |
| PAD-UFES-20 | – | disc inside | validation | accuracy | 0.824 | 0.848 | – | 0.842 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | validation | balanced accuracy | 0.825 | 0.849 | – | 0.843 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | validation | sensitivity | 0.846 | 0.883 | – | 0.870 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc inside | validation | specificity | 0.804 | 0.815 | – | 0.815 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | 0.5 | accuracy | 0.836 | 0.855 | – | 0.855 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | 0.5 | balanced accuracy | 0.837 | 0.855 | – | 0.855 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | 0.5 | sensitivity | 0.846 | 0.889 | – | 0.889 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | 0.5 | specificity | 0.827 | 0.821 | – | 0.821 (T3 (unmodified + disc inside + disc outside)) | T5 |
| PAD-UFES-20 | – | disc outside | validation | accuracy | 0.833 | 0.852 | – | 0.848 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | validation | balanced accuracy | 0.834 | 0.852 | – | 0.849 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | validation | sensitivity | 0.846 | 0.883 | – | 0.877 (T3 (unmodified + disc inside + disc outside)) | T4 |
| PAD-UFES-20 | – | disc outside | validation | specificity | 0.821 | 0.821 | – | 0.821 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | unmodified | 0.5 | accuracy | 0.912 | 0.917 | – | 0.917 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | unmodified | 0.5 | balanced accuracy | 0.849 | 0.856 | – | 0.856 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | unmodified | 0.5 | sensitivity | 0.746 | 0.756 | – | 0.756 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | unmodified | 0.5 | specificity | 0.953 | 0.956 | – | 0.956 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | unmodified | validation | accuracy | 0.903 | 0.907 | – | 0.906 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | unmodified | validation | balanced accuracy | 0.906 | 0.895 | – | 0.901 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | unmodified | validation | sensitivity | 0.911 | 0.876 | – | 0.893 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | unmodified | validation | specificity | 0.901 | 0.915 | – | 0.909 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc inside | 0.5 | accuracy | 0.912 | 0.917 | – | 0.918 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc inside | 0.5 | balanced accuracy | 0.849 | 0.854 | – | 0.855 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc inside | 0.5 | sensitivity | 0.746 | 0.749 | – | 0.749 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc inside | 0.5 | specificity | 0.953 | 0.959 | – | 0.960 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc inside | validation | accuracy | 0.898 | 0.906 | – | 0.906 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc inside | validation | balanced accuracy | 0.902 | 0.893 | – | 0.901 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | disc inside | validation | sensitivity | 0.907 | 0.873 | – | 0.893 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | disc inside | validation | specificity | 0.896 | 0.914 | – | 0.909 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc outside | 0.5 | accuracy | 0.911 | 0.913 | – | 0.914 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc outside | 0.5 | balanced accuracy | 0.849 | 0.854 | – | 0.855 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc outside | 0.5 | sensitivity | 0.746 | 0.756 | – | 0.756 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc outside | 0.5 | specificity | 0.952 | 0.952 | – | 0.953 (T3 (unmodified + disc inside + disc outside)) | T3 |
| HAM10000 | – | disc outside | validation | accuracy | 0.902 | 0.906 | – | 0.904 (T3 (unmodified + disc inside + disc outside)) | T4 |
| HAM10000 | – | disc outside | validation | balanced accuracy | 0.904 | 0.895 | – | 0.900 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | disc outside | validation | sensitivity | 0.907 | 0.876 | – | 0.893 (T3 (unmodified + disc inside + disc outside)) | T5 |
| HAM10000 | – | disc outside | validation | specificity | 0.900 | 0.914 | – | 0.907 (T3 (unmodified + disc inside + disc outside)) | T4 |
