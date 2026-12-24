# A85: AUROC in %, trained on ISIC 2019 (bias 0, split 1)

| Classifier | Derm7pt-D | Derm7pt-C | PAD | PH2 | Mean |
|---|---|---|---|---|---|
| T5, PanDerm-L | 83.85 | 71.03 | 77.49 | 89.52 | 80.47 |
| T4, PanDerm-L | **84.56** | 69.99 | 79.21 | 88.25 | 80.50 |
| RW-all, PanDerm-L | 82.39 | 69.61 | 74.57 | 86.08 | 78.16 |
| N0, PanDerm-L | 81.79 | 67.78 | 72.22 | 85.69 | 76.87 |
| T5, ViT-B/16 (ImageNet) | 79.77 | 65.13 | 80.13 | 92.06 | 79.28 |
| T4, ViT-B/16 (ImageNet) | 82.04 | 63.89 | 78.93 | 92.98 | 79.46 |
| RW-all, ViT-B/16 (ImageNet) | 81.51 | 64.70 | 78.16 | 89.73 | 78.53 |
| N0, ViT-B/16 (ImageNet) | 80.09 | 62.91 | 75.18 | 90.12 | 77.08 |
| ERM (published) | 81.42 | 69.81 | 77.96 | 91.50 | 80.17 |
| DRO (published) | 82.55 | 72.86 | 80.02 | 84.97 | 80.10 |
| MMLD (published) | 79.60 | 69.00 | 88.80 | 81.30 | 79.68 |
| DoPrompt (published) | 82.38 | 71.61 | 83.81 | 91.33 | 82.06 |
| SelfReg (published) | 82.49 | 74.82 | 79.93 | 91.03 | 82.07 |
| EPVT (published) | 83.25 | 74.52 | 87.41 | 92.53 | 84.43 |
| PLDG (published) | 83.69 | 72.03 | **89.92** | 89.09 | 83.68 |
| APDG (published) | 83.89 | **78.34** | 87.55 | **93.28** | **85.77** |

Bold: highest value of the column.  Published values: Table 1 of APDG (MICCAI 2026); other encoder and training.
