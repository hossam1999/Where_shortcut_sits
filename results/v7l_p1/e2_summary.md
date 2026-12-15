# E2 — location test on lesion-disjoint folds (malignant vs benign)

Feasible images: 12131 of 12413; excluded by diagnosis {'nevus': 144, 'melanoma': 93, 'basal cell carcinoma': 27, 'seborrheic keratosis': 8, 'solar lentigo': 4, 'actinic keratosis': 3, 'vascular lesion': 2, 'squamous cell carcinoma': 1}; lesions with an excluded image 206, fully excluded 16.

## Reversed-test AUROC by arm (validation in the training environment; mean of 5 folds [97.5 % lesion-level interval]); clean AUROC beside

| arm | inside reversed | outside reversed | inside clean | outside clean |
|---|---|---|---|---|
| R0 | 0.3871 [0.3346, 0.4338] | 0.5207 [0.4639, 0.5702] | 0.8495 [0.8147, 0.8785] | 0.8445 [0.8085, 0.8743] |
| R2 | 0.4185 [0.3622, 0.4693] | 0.8553 [0.8204, 0.8848] | 0.8551 [0.8215, 0.8833] | 0.8553 [0.8204, 0.8848] |
| R4 | 0.5034 [0.4449, 0.5549] | 0.7086 [0.6611, 0.7507] | 0.8707 [0.8382, 0.8979] | 0.8557 [0.8221, 0.8853] |
| R5_d | 0.5034 [0.4449, 0.5549] | 0.7086 [0.6611, 0.7507] | 0.8707 [0.8382, 0.8979] | 0.8557 [0.8221, 0.8853] |
| R5_df | 0.5034 [0.4449, 0.5549] | 0.7086 [0.6611, 0.7507] | 0.8707 [0.8382, 0.8979] | 0.8557 [0.8221, 0.8853] |
| R7_d | 0.7616 [0.7205, 0.7978] | 0.8107 [0.7717, 0.8452] | 0.8414 [0.8065, 0.8718] | 0.8587 [0.8253, 0.8875] |
| R7_df | 0.7562 [0.7169, 0.7912] | 0.8043 [0.7657, 0.8380] | 0.8390 [0.8056, 0.8682] | 0.8557 [0.8227, 0.8842] |

## Primary contrasts (inside reversed AUROC, training-environment validation; Bonferroni over 2, 97.5 %)

- **L1** (R7_df − R0): +0.3691 [+0.3368, +0.4048] → improved (clean-test AUROC beside: 0.8390 vs 0.8495)
- **L2** (R7_df − R5_df): +0.2528 [+0.2266, +0.2838] → improved (clean-test AUROC beside: 0.8390 vs 0.8707)

## Secondary (descriptive)

| contrast | position | validation | test | metric | diff | 97.5 % interval |
|---|---|---|---|---|---|---|
| L1 (R7_df − R0) | inside | train_env | test | bacc | +0.2151 | [+0.1876, +0.2436] |
| L1 (R7_df − R0) | inside | train_env | test | wf1 | +0.1572 | [+0.1365, +0.1785] |
| L2 (R7_df − R5_df) | inside | train_env | test | bacc | +0.1856 | [+0.1656, +0.2076] |
| L2 (R7_df − R5_df) | inside | train_env | test | wf1 | +0.2190 | [+0.2019, +0.2363] |
| R7_flags (R7_df − R7_d) | inside | train_env | test | auroc | -0.0054 | [-0.0113, +0.0007] |
| R7_flags (R7_df − R7_d) | inside | train_env | test | bacc | -0.0068 | [-0.0163, +0.0028] |
| R7_flags (R7_df − R7_d) | inside | train_env | test | wf1 | -0.0040 | [-0.0097, +0.0014] |
| R5_flags (R5_df − R5_d) | inside | train_env | test | auroc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | inside | train_env | test | bacc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | inside | train_env | test | wf1 | +0.0000 | [+0.0000, +0.0000] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | test | auroc | +0.3745 | [+0.3432, +0.4086] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | test | bacc | +0.2219 | [+0.1935, +0.2504] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | test | wf1 | +0.1612 | [+0.1394, +0.1831] |
| masking (R2 − R0) | inside | train_env | test | auroc | +0.0314 | [+0.0105, +0.0518] |
| masking (R2 − R0) | inside | train_env | test | bacc | -0.0395 | [-0.0643, -0.0145] |
| masking (R2 − R0) | inside | train_env | test | wf1 | -0.1565 | [-0.1789, -0.1324] |
| views (R4 − R2) | inside | train_env | test | auroc | +0.0849 | [+0.0708, +0.0998] |
| views (R4 − R2) | inside | train_env | test | bacc | +0.0690 | [+0.0552, +0.0831] |
| views (R4 − R2) | inside | train_env | test | wf1 | +0.0946 | [+0.0811, +0.1079] |
| L1 (R7_df − R0) | inside | train_env | clean | auroc | -0.0104 | [-0.0366, +0.0169] |
| L1 (R7_df − R0) | inside | train_env | clean | bacc | +0.1247 | [+0.0978, +0.1530] |
| L1 (R7_df − R0) | inside | train_env | clean | wf1 | +0.0554 | [+0.0303, +0.0827] |
| L2 (R7_df − R5_df) | inside | train_env | clean | auroc | -0.0317 | [-0.0472, -0.0164] |
| L2 (R7_df − R5_df) | inside | train_env | clean | bacc | +0.0210 | [+0.0023, +0.0417] |
| L2 (R7_df − R5_df) | inside | train_env | clean | wf1 | -0.0106 | [-0.0244, +0.0045] |
| R7_flags (R7_df − R7_d) | inside | train_env | clean | auroc | -0.0024 | [-0.0070, +0.0025] |
| R7_flags (R7_df − R7_d) | inside | train_env | clean | bacc | -0.0072 | [-0.0169, +0.0024] |
| R7_flags (R7_df − R7_d) | inside | train_env | clean | wf1 | -0.0032 | [-0.0093, +0.0027] |
| R5_flags (R5_df − R5_d) | inside | train_env | clean | auroc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | inside | train_env | clean | bacc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | inside | train_env | clean | wf1 | +0.0000 | [+0.0000, +0.0000] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | clean | auroc | -0.0081 | [-0.0343, +0.0190] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | clean | bacc | +0.1319 | [+0.1043, +0.1598] |
| R7d_vs_R0 (R7_d − R0) | inside | train_env | clean | wf1 | +0.0586 | [+0.0327, +0.0866] |
| masking (R2 − R0) | inside | train_env | clean | auroc | +0.0056 | [-0.0114, +0.0234] |
| masking (R2 − R0) | inside | train_env | clean | bacc | +0.0881 | [+0.0640, +0.1121] |
| masking (R2 − R0) | inside | train_env | clean | wf1 | +0.0570 | [+0.0377, +0.0773] |
| views (R4 − R2) | inside | train_env | clean | auroc | +0.0156 | [+0.0065, +0.0257] |
| views (R4 − R2) | inside | train_env | clean | bacc | +0.0156 | [+0.0038, +0.0282] |
| views (R4 − R2) | inside | train_env | clean | wf1 | +0.0090 | [+0.0006, +0.0178] |
| L1 (R7_df − R0) | outside | train_env | test | auroc | +0.2836 | [+0.2506, +0.3226] |
| L1 (R7_df − R0) | outside | train_env | test | bacc | +0.2015 | [+0.1736, +0.2329] |
| L1 (R7_df − R0) | outside | train_env | test | wf1 | +0.1403 | [+0.1206, +0.1609] |
| L2 (R7_df − R5_df) | outside | train_env | test | auroc | +0.0957 | [+0.0806, +0.1132] |
| L2 (R7_df − R5_df) | outside | train_env | test | bacc | +0.0829 | [+0.0664, +0.1018] |
| L2 (R7_df − R5_df) | outside | train_env | test | wf1 | +0.0907 | [+0.0787, +0.1026] |
| R7_flags (R7_df − R7_d) | outside | train_env | test | auroc | -0.0065 | [-0.0112, -0.0018] |
| R7_flags (R7_df − R7_d) | outside | train_env | test | bacc | -0.0088 | [-0.0165, -0.0008] |
| R7_flags (R7_df − R7_d) | outside | train_env | test | wf1 | -0.0063 | [-0.0116, -0.0013] |
| R5_flags (R5_df − R5_d) | outside | train_env | test | auroc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | outside | train_env | test | bacc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | outside | train_env | test | wf1 | +0.0000 | [+0.0000, +0.0000] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | test | auroc | +0.2901 | [+0.2588, +0.3273] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | test | bacc | +0.2103 | [+0.1831, +0.2402] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | test | wf1 | +0.1466 | [+0.1263, +0.1672] |
| masking (R2 − R0) | outside | train_env | test | auroc | +0.3347 | [+0.2975, +0.3784] |
| masking (R2 − R0) | outside | train_env | test | bacc | +0.2438 | [+0.2135, +0.2780] |
| masking (R2 − R0) | outside | train_env | test | wf1 | +0.1705 | [+0.1487, +0.1928] |
| views (R4 − R2) | outside | train_env | test | auroc | -0.1468 | [-0.1715, -0.1249] |
| views (R4 − R2) | outside | train_env | test | bacc | -0.1253 | [-0.1471, -0.1055] |
| views (R4 − R2) | outside | train_env | test | wf1 | -0.1209 | [-0.1356, -0.1056] |
| L1 (R7_df − R0) | outside | train_env | clean | auroc | +0.0112 | [-0.0108, +0.0352] |
| L1 (R7_df − R0) | outside | train_env | clean | bacc | +0.1133 | [+0.0847, +0.1450] |
| L1 (R7_df − R0) | outside | train_env | clean | wf1 | +0.0264 | [+0.0032, +0.0525] |
| L2 (R7_df − R5_df) | outside | train_env | clean | auroc | +0.0000 | [-0.0093, +0.0095] |
| L2 (R7_df − R5_df) | outside | train_env | clean | bacc | +0.0162 | [-0.0007, +0.0348] |
| L2 (R7_df − R5_df) | outside | train_env | clean | wf1 | -0.0052 | [-0.0162, +0.0061] |
| R7_flags (R7_df − R7_d) | outside | train_env | clean | auroc | -0.0030 | [-0.0070, +0.0009] |
| R7_flags (R7_df − R7_d) | outside | train_env | clean | bacc | -0.0067 | [-0.0146, +0.0012] |
| R7_flags (R7_df − R7_d) | outside | train_env | clean | wf1 | -0.0037 | [-0.0089, +0.0014] |
| R5_flags (R5_df − R5_d) | outside | train_env | clean | auroc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | outside | train_env | clean | bacc | +0.0000 | [+0.0000, +0.0000] |
| R5_flags (R5_df − R5_d) | outside | train_env | clean | wf1 | +0.0000 | [+0.0000, +0.0000] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | clean | auroc | +0.0142 | [-0.0064, +0.0366] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | clean | bacc | +0.1200 | [+0.0924, +0.1500] |
| R7d_vs_R0 (R7_d − R0) | outside | train_env | clean | wf1 | +0.0301 | [+0.0067, +0.0563] |
| masking (R2 − R0) | outside | train_env | clean | auroc | +0.0109 | [-0.0124, +0.0351] |
| masking (R2 − R0) | outside | train_env | clean | bacc | +0.1172 | [+0.0853, +0.1525] |
| masking (R2 − R0) | outside | train_env | clean | wf1 | -0.0007 | [-0.0279, +0.0298] |
| views (R4 − R2) | outside | train_env | clean | auroc | +0.0003 | [-0.0136, +0.0141] |
| views (R4 − R2) | outside | train_env | clean | bacc | -0.0202 | [-0.0432, +0.0002] |
| views (R4 − R2) | outside | train_env | clean | wf1 | +0.0322 | [+0.0160, +0.0474] |
| L1 (R7_df − R0) | inside | val50 | test | auroc | +0.3951 | [+0.3630, +0.4313] |
| L1 (R7_df − R0) | inside | val50 | test | bacc | +0.2401 | [+0.2119, +0.2688] |
| L1 (R7_df − R0) | inside | val50 | test | wf1 | +0.1671 | [+0.1453, +0.1891] |
| L2 (R7_df − R5_df) | inside | val50 | test | auroc | -0.0023 | [-0.0097, +0.0057] |
| L2 (R7_df − R5_df) | inside | val50 | test | bacc | -0.0103 | [-0.0209, -0.0000] |
| L2 (R7_df − R5_df) | inside | val50 | test | wf1 | -0.0012 | [-0.0082, +0.0058] |
| R7_flags (R7_df − R7_d) | inside | val50 | test | auroc | -0.0149 | [-0.0216, -0.0078] |
| R7_flags (R7_df − R7_d) | inside | val50 | test | bacc | -0.0182 | [-0.0290, -0.0076] |
| R7_flags (R7_df − R7_d) | inside | val50 | test | wf1 | -0.0097 | [-0.0169, -0.0028] |
| R5_flags (R5_df − R5_d) | inside | val50 | test | auroc | -0.0180 | [-0.0257, -0.0108] |
| R5_flags (R5_df − R5_d) | inside | val50 | test | bacc | -0.0152 | [-0.0253, -0.0046] |
| R5_flags (R5_df − R5_d) | inside | val50 | test | wf1 | -0.0126 | [-0.0195, -0.0057] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | test | auroc | +0.4100 | [+0.3786, +0.4440] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | test | bacc | +0.2583 | [+0.2297, +0.2871] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | test | wf1 | +0.1768 | [+0.1545, +0.1995] |
| masking (R2 − R0) | inside | val50 | test | auroc | +0.1702 | [+0.1380, +0.2047] |
| masking (R2 − R0) | inside | val50 | test | bacc | +0.0934 | [+0.0669, +0.1216] |
| masking (R2 − R0) | inside | val50 | test | wf1 | +0.0526 | [+0.0328, +0.0729] |
| views (R4 − R2) | inside | val50 | test | auroc | +0.0329 | [+0.0089, +0.0558] |
| views (R4 − R2) | inside | val50 | test | bacc | +0.0240 | [+0.0033, +0.0439] |
| views (R4 − R2) | inside | val50 | test | wf1 | +0.0205 | [+0.0056, +0.0352] |
| L1 (R7_df − R0) | inside | val50 | clean | auroc | +0.0018 | [-0.0219, +0.0271] |
| L1 (R7_df − R0) | inside | val50 | clean | bacc | +0.1458 | [+0.1176, +0.1745] |
| L1 (R7_df − R0) | inside | val50 | clean | wf1 | +0.0589 | [+0.0315, +0.0884] |
| L2 (R7_df − R5_df) | inside | val50 | clean | auroc | -0.0083 | [-0.0149, -0.0021] |
| L2 (R7_df − R5_df) | inside | val50 | clean | bacc | -0.0147 | [-0.0255, -0.0045] |
| L2 (R7_df − R5_df) | inside | val50 | clean | wf1 | -0.0070 | [-0.0140, -0.0003] |
| R7_flags (R7_df − R7_d) | inside | val50 | clean | auroc | -0.0079 | [-0.0142, -0.0013] |
| R7_flags (R7_df − R7_d) | inside | val50 | clean | bacc | -0.0159 | [-0.0275, -0.0048] |
| R7_flags (R7_df − R7_d) | inside | val50 | clean | wf1 | -0.0075 | [-0.0154, -0.0001] |
| R5_flags (R5_df − R5_d) | inside | val50 | clean | auroc | -0.0018 | [-0.0075, +0.0041] |
| R5_flags (R5_df − R5_d) | inside | val50 | clean | bacc | -0.0085 | [-0.0185, +0.0020] |
| R5_flags (R5_df − R5_d) | inside | val50 | clean | wf1 | -0.0026 | [-0.0093, +0.0039] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | clean | auroc | +0.0097 | [-0.0133, +0.0338] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | clean | bacc | +0.1617 | [+0.1325, +0.1909] |
| R7d_vs_R0 (R7_d − R0) | inside | val50 | clean | wf1 | +0.0663 | [+0.0379, +0.0969] |
| masking (R2 − R0) | inside | val50 | clean | auroc | -0.0584 | [-0.0877, -0.0276] |
| masking (R2 − R0) | inside | val50 | clean | bacc | +0.0709 | [+0.0465, +0.0964] |
| masking (R2 − R0) | inside | val50 | clean | wf1 | +0.0377 | [+0.0181, +0.0590] |
| views (R4 − R2) | inside | val50 | clean | auroc | +0.0456 | [+0.0256, +0.0656] |
| views (R4 − R2) | inside | val50 | clean | bacc | +0.0183 | [-0.0017, +0.0369] |
| views (R4 − R2) | inside | val50 | clean | wf1 | +0.0149 | [+0.0015, +0.0280] |
| L1 (R7_df − R0) | outside | val50 | test | auroc | +0.2901 | [+0.2571, +0.3292] |
| L1 (R7_df − R0) | outside | val50 | test | bacc | +0.2055 | [+0.1769, +0.2374] |
| L1 (R7_df − R0) | outside | val50 | test | wf1 | +0.1396 | [+0.1199, +0.1605] |
| L2 (R7_df − R5_df) | outside | val50 | test | auroc | -0.0080 | [-0.0131, -0.0034] |
| L2 (R7_df − R5_df) | outside | val50 | test | bacc | -0.0109 | [-0.0195, -0.0029] |
| L2 (R7_df − R5_df) | outside | val50 | test | wf1 | -0.0049 | [-0.0106, +0.0006] |
| R7_flags (R7_df − R7_d) | outside | val50 | test | auroc | -0.0076 | [-0.0129, -0.0024] |
| R7_flags (R7_df − R7_d) | outside | val50 | test | bacc | -0.0074 | [-0.0165, +0.0023] |
| R7_flags (R7_df − R7_d) | outside | val50 | test | wf1 | -0.0055 | [-0.0118, +0.0008] |
| R5_flags (R5_df − R5_d) | outside | val50 | test | auroc | +0.0024 | [-0.0040, +0.0093] |
| R5_flags (R5_df − R5_d) | outside | val50 | test | bacc | +0.0031 | [-0.0071, +0.0141] |
| R5_flags (R5_df − R5_d) | outside | val50 | test | wf1 | -0.0022 | [-0.0088, +0.0045] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | test | auroc | +0.2977 | [+0.2665, +0.3351] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | test | bacc | +0.2129 | [+0.1855, +0.2429] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | test | wf1 | +0.1450 | [+0.1249, +0.1658] |
| masking (R2 − R0) | outside | val50 | test | auroc | +0.3347 | [+0.2975, +0.3784] |
| masking (R2 − R0) | outside | val50 | test | bacc | +0.2438 | [+0.2135, +0.2780] |
| masking (R2 − R0) | outside | val50 | test | wf1 | +0.1705 | [+0.1487, +0.1928] |
| views (R4 − R2) | outside | val50 | test | auroc | -0.1258 | [-0.1481, -0.1065] |
| views (R4 − R2) | outside | val50 | test | bacc | -0.1047 | [-0.1270, -0.0847] |
| views (R4 − R2) | outside | val50 | test | wf1 | -0.0820 | [-0.0968, -0.0669] |
| L1 (R7_df − R0) | outside | val50 | clean | auroc | +0.0133 | [-0.0076, +0.0363] |
| L1 (R7_df − R0) | outside | val50 | clean | bacc | +0.1165 | [+0.0875, +0.1490] |
| L1 (R7_df − R0) | outside | val50 | clean | wf1 | +0.0234 | [-0.0006, +0.0506] |
| L2 (R7_df − R5_df) | outside | val50 | clean | auroc | -0.0049 | [-0.0093, -0.0010] |
| L2 (R7_df − R5_df) | outside | val50 | clean | bacc | -0.0088 | [-0.0180, -0.0005] |
| L2 (R7_df − R5_df) | outside | val50 | clean | wf1 | -0.0030 | [-0.0090, +0.0029] |
| R7_flags (R7_df − R7_d) | outside | val50 | clean | auroc | -0.0045 | [-0.0092, +0.0001] |
| R7_flags (R7_df − R7_d) | outside | val50 | clean | bacc | -0.0047 | [-0.0140, +0.0048] |
| R7_flags (R7_df − R7_d) | outside | val50 | clean | wf1 | -0.0034 | [-0.0098, +0.0030] |
| R5_flags (R5_df − R5_d) | outside | val50 | clean | auroc | +0.0015 | [-0.0037, +0.0069] |
| R5_flags (R5_df − R5_d) | outside | val50 | clean | bacc | +0.0028 | [-0.0074, +0.0139] |
| R5_flags (R5_df − R5_d) | outside | val50 | clean | wf1 | -0.0034 | [-0.0102, +0.0035] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | clean | auroc | +0.0179 | [-0.0015, +0.0386] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | clean | bacc | +0.1213 | [+0.0935, +0.1519] |
| R7d_vs_R0 (R7_d − R0) | outside | val50 | clean | wf1 | +0.0268 | [+0.0029, +0.0537] |
| masking (R2 − R0) | outside | val50 | clean | auroc | +0.0109 | [-0.0124, +0.0351] |
| masking (R2 − R0) | outside | val50 | clean | bacc | +0.1172 | [+0.0853, +0.1525] |
| masking (R2 − R0) | outside | val50 | clean | wf1 | -0.0007 | [-0.0279, +0.0298] |
| views (R4 − R2) | outside | val50 | clean | auroc | -0.0094 | [-0.0241, +0.0049] |
| views (R4 − R2) | outside | val50 | clean | bacc | -0.0313 | [-0.0556, -0.0097] |
| views (R4 − R2) | outside | val50 | clean | wf1 | +0.0280 | [+0.0102, +0.0451] |

Clean-to-reversed loss and the location interaction (inside minus outside benefit over R0): `e2_arms.csv` (quantities `auroc_loss`, `benefit_over_R0_interaction`). A non-significant difference is not equivalence.
