# Published targets for E6 and E7 — recorded 2026-12-15 ~17:45 UTC, before any E6 / E7 run

## E6 — PanDerm (Yan et al., *Nature Medicine* 2025), HAM10000 linear probe
- Source: Nature article https://www.nature.com/articles/s41591-025-03747-y → Supplementary information PDF
  https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-025-03747-y/MediaObjects/41591_2025_3747_MOESM1_ESM.pdf
  (24 pages; SHA-256 `1da9a2debd99d10909f49ec1baee643b19ab62bafb8e1e4793d95485fb2d6223`).
- **Supplementary Data Table 3, PDF page 2 (printed page number 1)**: "Performance comparison between BioMedGPT and PanDerm models on
  HAM10000. Models are evaluated using both fine-tuning and linear probing (LP) approaches. Performance is reported using Accuracy
  and Weighted F1 score metrics."

| Model | Accuracy | Weighted F1 |
|---|---|---|
| BioMedGPT (finetune) | 0.7394 | 0.7740 |
| BioMedGPT (Linear probe) | 0.7149 | 0.6816 |
| PanDerm (Finetune) | 0.8538 | 0.8538 |
| **PanDerm (Linear probe)** | **0.8306** | **0.8252** |

- **Target: weighted F1 0.8252 (accuracy 0.8306)** — identical to the values in the registration (no difference to log). No CI and no
  training-data fraction are given; the same row appears as Extended Data Table 39 of arXiv 2410.15038v3.
- Gate (registration): their code, their split, PanDerm-Large; weighted F1 within 0.05 of 0.8252 → reproduced (also reported at 0.03).
- Their HAM10000 split: PanDerm's README benchmark archive (Google Drive id 1D9Q4B50Z5tyj5fd5EE9QWmFrg66vGvfA) contains
  `HAM10000_clean/ISIC2018_splits/HAM_clean.csv` → a released split exists; E6 proceeds.

## E7 — DermLIP (Derm1M, Yan et al., ICCV 2025), full-shot linear probe
- Source: arXiv 2503.14911v2 PDF (https://arxiv.org/pdf/2503.14911; 23 pages; SHA-256
  `6d57a3037f2483d0ce36dacb509455ef2a9dddc58f190199a78794d480c39972`). The ICCV open-access PDF returned HTTP 403 to automated
  fetching; the arXiv version is used.
- Benchmark protocol: github.com/SiyuanYan1/Derm1M @ 92d8fa9, `script/linear_prob_benchmark.sh`: models
  `hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256` and `hf-hub:redlessone/DermLIP_ViT-B-16`; datasets HAM, PAD, f17k-113,
  Daffodil with `../data/meta/{HAM,PAD,F17K,Daffodil}-LP.csv`; `linear_eval.py --batch_size 1000 --percent_data 1`; benchmark data
  from the README's Google Drive file (id 1w8Tf74YrHusMqbk72WQjtnninKWTCapu).
- **Table 3, PDF page 6** (arXiv PDF pages carry no printed numbers): "Benchmarking results on Linear Evaluation (Acc) across different
  label ratios." Metric: **accuracy**. Full-shot (100 %) values:

| Model (vision / text) | HAM (7) | F17K (113) | PAD (6) | Daffodil (5) | Average |
|---|---|---|---|---|---|
| DermLIP ViT-B16 / GPT77 | .852 | .510 | .761 | .964 | .772 |
| DermLIP PanDerm-B / PMB256 | .881 | .570 | .740 | .982 | .793 |
| PanDerm-L (for reference) | .878 | .584 | .759 | .987 | .802 |

  (Supplementary Table 6, PDF page 18, repeats the CLIP / ViT-B16 / GPT77 row at four decimals: HAM 0.8523, F17K 0.5102,
  PAD 0.7614, Daffodil 0.9644.)
- Dataset use (registration E7.1): HAM10000 and PAD-UFES-20 are prepared in P1. Fitzpatrick17k is skipped (listed in the prompt as
  needing an account / licence acceptance). Daffodil: used only if its data come with the public benchmark archive without an
  account or licence acceptance; otherwise listed and skipped (decided when the archive is opened, before any run).
- Gate per dataset: their script, their split, their metric (accuracy), full-shot; within 0.05 of the published value → reproduced.

### E7 addendum — 2026-12-15 18:35 UTC, before any E7 run
Derm1M's benchmark archive returns 404; E7 uses the same group's DermFM-Zero linear-probe splits for HAM10000 and PAD-UFES-20 (STATUS.md
deviation, A71 amendment). Targets unchanged (Derm1M Table 3, PDF page 6, accuracy, 100 %): HAM .852 / .881, PAD .761 / .740 for
DermLIP ViT-B16 / PanDerm-B. Fitzpatrick17k and Daffodil are not in that benchmark's linear-probe set → skipped and listed.
