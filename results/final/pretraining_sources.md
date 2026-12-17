# Stated pretraining sources of DermFM-Zero and PanDerm (A73 Amendments 4 / 5; record only)

Written 2026-12-17, before any Step 3 test score of vF-img-PD or of any other model of ours. This file only records what the
publications state. Nothing here was used to change a setting.

## DermFM-Zero-Open (the checkpoint used in v13–v23, vF, vF-img and Step 1)

Source: *DermFM-Zero-Open: Technical Report* (Yan & Li, September 2026; `third_party/DermFM-Zero/docs/DermFM-Zero-Open_Technical_Report.pdf`,
Section 2, Table 1).

- The vision encoder is **initialised from PanDerm** (PanDerm-Large, ViT-L/16). It is then trained further on **517,455 publicly
  sourced image–text pairs**:

| Source (as stated) | Images | % |
|---|---|---|
| Public (from **DermNet**) | 23,882 | 4.6 |
| IIYI (Derm1M) | 53,747 | 10.4 |
| PubMed (Derm1M) | 77,552 | 15.0 |
| Reddit (Derm1M) | 1,173 | 0.2 |
| Textbook (Derm1M) | 39,656 | 7.7 |
| Twitter (Derm1M) | 6,116 | 1.2 |
| YouTube (Derm1M) | 38,297 | 7.4 |
| Search engine | 150,032 | 29.0 |
| Dermweb | 26,604 | 5.1 |
| **Derm12345 + Hiba** | 22,961 | 4.4 |
| **ISIC** | 32,651 | 6.3 |
| **MSKCC** | 10,618 | 2.1 |
| **BCN20000** | 17,639 | 3.4 |
| F17K (Fitzpatrick17k) | 16,527 | 3.2 |

- **Step 3 sources named in this list: Dermnet, HIBA ("Derm12345 + Hiba") and MSKCC.** ISIC (the archive behind HIBA, MSKCC,
  HAM10000, BCN20000 and the ISIC 2018 / 2019 trap sets) and BCN20000 are listed too.
- The report gives near-duplicate overlap rates (SSCD, cosine ≥ 0.75) only for its zero-shot benchmarks: HAM 1.20 %, PAD 0.22 %,
  ISIC2020 1.57 %, PH2 12.50 %, SNU 0.14 %, SD-128 1.64 %, Daffodil 13.51 % (Table 2). It gives none for HIBA, MSKCC, Dermnet or PATCH16.
- The original (paper) DermFM-Zero checkpoint was trained on more than 3 million images, including institutional data (README; report
  Section 1). It was never used here.
- **Consequence (Amendment 5):** the encoder may have seen test images of three Step 3 datasets. DermFM-Zero is removed from the
  method and from every comparison. The Open gate runs on the Step 3 sets (HIBA 0.993, MSKCC 0.936, Dermnet 0.860) stay as a record only.

## PanDerm (PanDerm-L; the comparator's encoder and, from Amendment 5, the only encoder of vF-img-PD)

Source: Yan et al., *Nature Medicine* 2025, Methods, "Pretraining dataset for developing PanDerm".

- 2,149,706 unlabelled images in 4 modalities from 11 sources: 757,890 TBP tiles, 537,047 dermatopathology tiles, 460,328 clinical
  and 384,441 dermoscopic images. The encoder starts from ImageNet-1K. A CLIP-Large teacher, pretrained on web image–text data, guides the
  latent targets.
- Sources:
  - **In-house:** MYM cohort (TBP tiles, plus dermoscopy with HOP), HOP cohort, MMT (316,399 dermoscopic + 310,951 clinical images,
    Australia / New Zealand clinics), ACEMID pathology pilot, NSSI (29,832 dermoscopic), Edu1 (81,947 clinical), Edu2 (67,430 clinical).
  - **Public:** ISIC2024 (352,034 TBP tiles), TCGA-SKCM (377,764 histopathology patches), **UAH89k** (269 histopathology whole-slide
    images from Heidelberg University, MVZ Trier and the Institute for Dermatopathology).
- **Step 3 sources named: none of HIBA, MSKCC or Dermnet is listed.**
  - ISIC2024 is the ISIC archive's TBP-tile challenge set (3D total-body-photo crops), not the dermoscopic images of HIBA or MSKCC.
  - **PATCH16** (heiDATA doi:10.11588/data/7QCR8S) is a Heidelberg histopathology patch set, and UAH89k is Heidelberg histopathology
    too. Whether PATCH16's slides are among UAH89k's 269 slides is not stated; it is **possible**.
  - The CLIP teacher's web data cannot be checked.
- This bears on both sides of the Step 3 primary comparison equally. vF-img-PD and the PanDerm-L probe use the same encoder and
  weights, so any such exposure is shared, and the verdict measures the method on top of the encoder (Amendment 4).
