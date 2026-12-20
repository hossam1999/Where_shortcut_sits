# T4-Z (binary) next to T4 — manuscript Tables 1–4

Registration T4ZB-20261220-v1 (exploratory, reused test sets, descriptive; T4's frozen per-split C / λ; T4, probe and CBDebug read from saved predictions, not rerun). T4-Z needs a lesion box at inference; T4 does not.

## Table 1 — reversed-test AUROC (BCN, PAD)

| dataset | position | probe (A0) | T4 | T4-Z | T4-Z − probe | T4-Z − T4 |
|---|---|---|---|---|---|---|
| BCN | inside | 0.3871 [0.3408, 0.4280] | 0.8817 [0.8555, 0.9036] | 0.8825 [0.8561, 0.9048] | 0.4954 [0.4631, 0.5322] | 0.0008 [-0.0038, 0.0050] |
| BCN | outside | 0.5207 [0.4705, 0.5642] | 0.8812 [0.8546, 0.9033] | 0.8826 [0.8559, 0.9051] | 0.3619 [0.3303, 0.3992] | 0.0014 [-0.0033, 0.0058] |
| PAD | inside | 0.5422 [0.4706, 0.6123] | 0.9149 [0.8789, 0.9466] | 0.9081 [0.8719, 0.9404] | 0.3658 [0.3113, 0.4204] | -0.0068 [-0.0161, 0.0022] |
| PAD | outside | 0.5721 [0.5009, 0.6423] | 0.9194 [0.8837, 0.9502] | 0.9104 [0.8741, 0.9428] | 0.3383 [0.2844, 0.3948] | -0.0089 [-0.0182, -0.0001] |

## Table 2 — ISIC / CBDebug intersection (same rows and draws as closeout/baseline_audit)

| row | clean | worse-position reversed |
|---|---|---|
| CBDebug | 0.4981 [0.4782, 0.5186] | 0.3524 [0.3352, 0.3687] |
| T4 | 0.6863 [0.6637, 0.7085] | 0.6809 [0.6581, 0.7031] |
| T4-Z | 0.6845 [0.6620, 0.7062] | 0.6814 [0.6583, 0.7030] |
| T4 − CBDebug | 0.1883 [0.1631, 0.2129] | 0.3284 [0.3018, 0.3552] |
| T4-Z − CBDebug | 0.1865 [0.1611, 0.2114] | 0.3290 [0.3024, 0.3553] |

## Table 3 — worse-position AUROC

| endpoint | T4 | T4-Z | T4-Z − T4 |
|---|---|---|---|
| BCN disc | 0.8812 [0.8546, 0.9032] | 0.8825 [0.8557, 0.9047] | 0.0013 [-0.0035, 0.0056] |
| PAD disc | 0.9149 [0.8789, 0.9466] | 0.9081 [0.8716, 0.9403] | -0.0068 [-0.0163, 0.0019] |
| ISIC (CBDebug splits) disc, full T4 test rows | 0.6799 [0.6570, 0.7020] | 0.6810 [0.6578, 0.7024] | 0.0011 [-0.0047, 0.0061] |
| BCN transferred hair | 0.8687 [0.8408, 0.8920] | 0.8710 [0.8427, 0.8944] | 0.0022 [-0.0026, 0.0068] |
| BCN neutral paste | 0.8748 [0.8476, 0.8974] | 0.8777 [0.8502, 0.9006] | 0.0029 [-0.0018, 0.0074] |

## Table 4 — reversed test, minimum over positions

| dataset | threshold | arm | BACC | sensitivity | specificity |
|---|---|---|---|---|---|
| PAD | 0.5 | T4-Z | 0.8209 | 0.8466 | 0.7952 |
| PAD | train_prevalence | T4-Z | 0.8240 | 0.8528 | 0.7952 |
| PAD | 0.5 | T4 | 0.8484 | 0.8896 | 0.8072 |
| PAD | train_prevalence | T4 | 0.8484 | 0.8896 | 0.8072 |
| BCN | 0.5 | T4-Z | 0.7712 | 0.6013 | 0.9411 |
| BCN | train_prevalence | T4-Z | 0.8039 | 0.7938 | 0.8139 |
| BCN | 0.5 | T4 | 0.7681 | 0.5928 | 0.9434 |
| BCN | train_prevalence | T4 | 0.7934 | 0.7872 | 0.7996 |
| CBD | 0.5 | T4-Z | 0.5455 | 0.1951 | 0.8890 |
| CBD | train_prevalence | T4-Z | 0.6325 | 0.6122 | 0.6528 |
| CBD | 0.5 | T4 | 0.5391 | 0.1901 | 0.8832 |
| CBD | train_prevalence | T4 | 0.6283 | 0.6321 | 0.6246 |

Intervals: 95 % percentile, 10,000 A8 FoldBoot draws (Table 2: the closeout intersection draws). Figure 3 (other encoders) is not extended: no ring features.
