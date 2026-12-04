# P13 comparison (test macro-F1; crossed seed x image bootstrap, 10,000)

| arm | information | ours | BIIGMA-Net | Δ | 95 % CI | Holm p | accuracy ours / theirs | status | beaten |
|---|---|---|---|---|---|---|---|---|---|
| a_biigma_mask_cmc | uses artifact labels BIIGMA-Net does not use | 0.7078 | 0.7863 | -0.0785 | [-0.1051, -0.0524] | 0.0004 | 0.8154 / 0.8739 | formal | False |
| b_dino518_mask_cmc | uses artifact labels BIIGMA-Net does not use | 0.7014 | 0.7863 | -0.0849 | [-0.1245, -0.0457] | 0.0004 | 0.7918 / 0.8739 | formal | False |
| c_umte | label-free (information-matched) | 0.6889 | 0.7863 | -0.0974 | [-0.1365, -0.0595] | 0.0004 | 0.7923 / 0.8739 | formal | False |
| d_effb0_mask_cmc | uses artifact labels BIIGMA-Net does not use | 0.6638 | 0.7863 | -0.1224 | [-0.1619, -0.0852] | 0.0004 | 0.8293 / 0.8739 | formal | False |
| erm_dino518 | label-free (information-matched) | 0.7053 | 0.7863 | -0.0809 | [-0.1222, -0.0426] |  | 0.8078 / 0.8739 | descriptive | False |
| mask_alone_dino518 | label-free (information-matched) | 0.6691 | 0.7863 | -0.1171 | [-0.1604, -0.0759] |  | 0.7953 / 0.8739 | descriptive | False |

The competitor's calibration can only favour the competitor (a win is conservative); its published numbers are best-on-test.
