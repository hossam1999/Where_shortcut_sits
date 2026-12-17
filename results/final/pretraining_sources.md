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

# Stated pretraining data of DermLIP (A73 Amendment 13 + addendum; labelling only)

Written 2026-12-17, **after** the DermLIP rows on HIBA / MSKCC / Dermnet had been scored and seen (Amendment 13 was prompted by them).
The placement rule (addendum) was fixed by the author before this check was read. Nothing here changes a setting, a fit or a score.

## Sources read
- **Derm1M paper:** Yan et al., *Derm1M: A Million-scale Vision-Language Dataset Aligned with Clinical Ontology Knowledge for
  Dermatology*, ICCV 2025, arXiv 2503.14911 (`/workspace/data/papers/derm1m.pdf`, 23 pages).
- **Derm1M README:** `third_party/Derm1M/README.md`, commit 92d8fa9.
- **Dataset card:** Hugging Face `redlessone/Derm1M` README (card only). The dataset files and their per-image `source` column were
  **not** downloaded. They sit behind a licence acceptance, which is not ours to give.
- **Model cards:** `redlessone/DermLIP_PanDerm-base-w-PubMed-256` and `redlessone/DermLIP_ViT-B-16`.
- **PanDerm:** `third_party/PanDerm/README.md` and the PanDerm paper (see the PanDerm section above).

## What they state
- **Derm1M sources** (paper p. 3, Sec. 3 "Step 1"): "YouTube. Our primary data source consists of educational dermatology videos …
  PubMed … from the PMC Open Access Subset … Medical Forums … particularly X/Twitter … other forums including IIYI and Reddit …
  Educational Materials … 68 dermatology educational materials such as clinical guidelines … **Public Datasets. We incorporated two
  public datasets including SCIN [37] and MSKCC [6]**, creating structured text descriptions … yielding 17,137 additional image-text
  pairs."
- **MSKCC part** (paper p. 14–15, Suppl. 7.5): "we created handcrafted image-text pairs using the publicly available SCIN [37] and MSKCC [6]
  datasets. … For the MSKCC dataset, we generated text descriptions by integrating anatomic site, lesion type, and diagnosis results
  into a structured template, yielding **10,619 image-text pairs**." Reference [6] is the ISIC 2017 challenge paper (Codella et al.,
  ISBI 2018). The ISIC archive's MSKCC collection is the source of our Step 3 MSKCC split (`results/final/datasets.md`).
- **Source shares** (paper p. 5 and Fig. 1a; README "Image sources"): YouTube 45.6 %, PubMed 19.4 %, medical forums 15.1 %, public
  datasets 10.1 %, educational materials 9.8 %. The README lists "YouTube, PubMed, medical forums, public datasets, teaching slides".
  The dataset card gives no source list beyond this.
- **Image-encoder initialisation** (paper Suppl. hyper-parameter table, p. 23, "Pretrain" row; model card "Vision encoder
  (PanDerm-base)"):
  - DermLIP PanDerm-B starts from **PanDerm-B**.
  - DermLIP ViT-B/16 starts from **OpenAI CLIP** (web data; cannot be checked).
  - PanDerm-B is the ViT-B release of PanDerm (README, 29/04/2025). Its checkpoint name `panderm_bb_data6` matches the Large
    model's `panderm_ll_data6`. Same pretraining data assumed, not stated: the PanDerm list above.
- **Named elsewhere, not as a source:**
  - DermNet appears only as a comparison dataset (p. 2 and Table 1, "DermNet [8], includes just 19,500 images").
  - HAM10000, PAD-UFES-20, Fitzpatrick17k and the ISIC concept set are evaluation sets (p. 6).
  - "ISIC2019 [6] and HAM10000" appear only as comparisons (p. 17).

## Per dataset (every dataset with a DermLIP row)

| Dataset (DermLIP rows) | Derm1M | PanDerm-B init. (PanDerm list) | Label for both DermLIP models |
|---|---|---|---|
| **MSKCC** (Step 3 split) | **Listed:** "MSKCC [6]", 10,619 pairs (p. 3; p. 14–15) | not listed | **encoder may have seen these images** |
| HIBA (Step 3 split) | not named | not listed | no listed overlap |
| Dermnet (Step 3 split; DermNet NZ / dermnet.com) | named only as a comparison dataset, not a source | not listed | no listed overlap |
| HAM10000 (DermLIP split; HAM location test) | evaluation set only | not listed (ISIC2024 is TBP tiles only) | no listed overlap |
| PAD-UFES-20 (DermLIP split; PAD location test E5; patient-separated PAD folds) | evaluation set only | not listed | no listed overlap |

Not used for any DermLIP row, recorded as asked:
- **ISIC archive:** only MSKCC is named. The citation is the ISIC 2017 challenge paper, which predates HAM10000 (2018), BCN20000 (2019)
  and HIBA (2023). BCN20000 is not named.
- **Heidelberg pathology:** not in Derm1M. It reaches DermLIP PanDerm-B only through PanDerm's UAH89k, the same caveat as PATCH16 above.
  No DermLIP row is on PATCH16.

**Caveats:**
- Forums, YouTube, PubMed and teaching materials can contain images from any of these datasets. Search-engine data is not listed for
  Derm1M. None of this is checkable without the per-image source column.
- "No listed overlap" means no listed overlap. It is not a finding of no overlap.

## Consequence (Amendment 13 + addendum)
- Rows on MSKCC for both DermLIP models are labelled "encoder may have seen these images". In `docs/VF_IMG_RESULTS.md` they go to a
  supplementary table, are excluded from the conclusions and are stated as not informative about superiority in either direction.
- All other DermLIP rows stay where Amendment 3 puts them.
- No row is dropped and no verdict changes. The column `source_label` in `complete_table.csv` carries the label.
