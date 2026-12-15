# P1 machine — running log (A71, docs/PREREGISTRATION_V7L_P1.md)

Machine: Vast.ai, 1 × Tesla V100-SXM2-32GB, 7 effective CPU cores, 440 GB RAM, US$0.1865/h (instance started 2026-12-15 13:31 UTC).
Budget: US$12 for Parts 1 and 2. Spend is logged here every 2 h.

## Fixed inputs (recorded before any feature is extracted)
- PanDerm code: github.com/SiyuanYan1/PanDerm @ fd7a807 (/workspace/third_party/PanDerm).
- PanDerm-Large weights `panderm_ll_data6_checkpoint-499.pth` (Google Drive link in PanDerm's README), 1,418,820,654 bytes,
  **SHA-256 23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2**.
- BCN20000 as released with PanDerm (their Google Drive archive): `bcn20000.csv` 12,413 images (train 9,930 / val 1,241 /
  test 1,242), 9 classes; images under /workspace/data/p26_panderm/bcn/BCN20000/images.
- Python 3.12, torch 2.11.0+cu128, timm 1.0.30 (as P26), scikit-learn 1.9.1 (repo requirements.txt).

## Deviations
- **2026-12-15 (before any P1 feature, fit or score; no P1 score seen) — lesion U-Net retrained.** The registration fixes
  "the shared lesion U-Net masks used in P26 (`masks224`); no new mask model". Neither P26's `masks224` nor the U-Net
  weights (`unet_resnet34_384.pt`) exist outside the earlier machines (the repository records that they were never archived:
  results/rerun_2026-09-28/SUMMARY_archived_reruns.md). With the author's OK (2026-12-15), the U-Net is retrained with the
  unchanged `scripts/data/train_lesion_unet.py` (ResNet-34 U-Net, 384 px, 25 epochs, ISIC 2018 Task 1 + HAM10000 manual
  masks, the same 10 % held-out groups, seed 0) and `masks224` is rebuilt for BCN20000 (`p26_panderm/arms.masks`) and for
  the CBDebug images (`p16_cbdebug/arms.py`) with P26's / P16's unchanged code. The new held-out Dice is reported beside the
  earlier one. Consequence: lesion-masked and ring-zoom features (R2–R7) and disc placements (E2, E3) come from masks that may
  differ slightly from P26's / P16's; R0 / R1 (whole image) are unaffected. Matching line appended to A71.

## Log
- 2026-12-15 13:55 UTC — setup: repo cloned, PanDerm @ fd7a807, weights hashed, BCN20000 unpacked; ISIC 2018 / 2019
  and HAM10000 masks downloading for the U-Net; CBDebug trap-set images being fetched (p16_cbdebug/data.py).
