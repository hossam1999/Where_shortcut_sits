# A85 status log (UTC)

## 2026-12-24 08:18 — start
- Machine total at the start: US$8.46 (44.25 h). Limits: 15 h and US$3 of new spend. **Forecast: about 3 h of work and US$0.5**, plus the wait for PH2.
- **Already here:** the ISIC 2019 images, masks, disc places and all PanDerm-L features and lesion crops of bias 0, split 1 (A77, A84); most ViT-B/16 whole-image features (A78); PAD-UFES-20 (A84); the U-Net; all code.
- **Made new:** the missing ViT-B/16 whole-image features, all ViT-B/16 lesion crops, and masks and features of the test collections.

## Data
| Collection | List | In the list | Found | Bootstrap unit |
|---|---|---|---|---|
| Derm7pt-D | `atlas-dermato-all.csv` | 872 | 872 | case (871) |
| Derm7pt-C | `atlas-clinical-all.csv` | 839 | **838** | case |
| PAD-UFES-20 | `padufes-test-wocarc.csv` | 531 | 531 | patient (385) |
| PH2 | `ph2.csv` | 200 | 200 (from 08:40) | image |

- The lists come with Bissoto's repository (@ 54b20fbc). EPVT's evaluation code reads these four files, and their counts are the registered ones.
- **Derm7pt:** Kaggle copy `menakamohanakumar/derm7pt`, sha256 `e1c92eee…`, equal to the copy recorded on 2026-12-17. The clinical image `nbl051` is not in the official release (its case has the dermoscopic file in both columns), so it cannot be tested.
- **PH2:** the download link of the official page (`fc.up.pt/addi`, archived copy) is dead, and the page itself returns 404. Login-free copies exist only as unofficial re-uploads. PH2's terms forbid redistribution, so none was used. **The author was asked for the file.**
- **Training set:** 12,343 training and 2,057 validation images in Bissoto's files (EPVT prints 12,360 and 2,057). As in A77 and A84, every classifier uses only the images on which the disc can be placed.
- **Published table:** DoPrompt's registered mean (82.06) is not the mean of its four values (82.28). The registered value is kept. No other row differs, and the comparison value 85.77 is not affected.

## Decisions taken before any fit, test label or score
1. **ViT-B/16** is A78's encoder for ISIC 2019: torchvision `IMAGENET1K_V1`, the file EPVT starts from. Whole-image blocks are A78's. Its lesion crop follows the recipe of the PanDerm-L crop: class token and mean patch token after the final normalisation, mean of the last four layers, 8 views.
2. **N0 and RW-all** are fitted on unmodified images as before, with A84's five values of C. As registered, C is now chosen by A84's balanced validation AUROC, not by the plain one.
3. **T4** is also chosen by the balanced score (called T4-bal in A84).
4. **Lesion masks of the test images:** A84's code replaces an empty mask by a full one. The protocol wants the whole image there, so an empty mask stays empty and the crop is the whole image.
5. **Second threshold:** A84's rule, the highest balanced accuracy on the classifier's own validation images.
6. **Intervals:** Poisson weights per unit (the code of A77 to A84), separate draws per collection. The two Derm7pt collections share 839 cases, so P1 and P2 are also computed with those cases drawn together. That is a check and not the registered result.
7. **PH2 predictions** will not be committed, because its terms forbid redistribution. Its bootstrap draws will be, so that all tables can be rebuilt.
8. **Order:** PH2 can be added after the freeze of the classifiers. Its hashes are then pushed in `features_late.json` before any collection is scored. No collection is scored before all four are ready.

## Checks
- 11 tests on made-up data pass.
- The new GPU code gives the stored features of A77, A78 and A84 back without any difference, and the same masks (24 images, `gpucheck.json`).
- **Near-duplicates** (perceptual hash, distance 8 or less, against 20,599 ISIC 2019 images): see `near_duplicates.json`.

## 2026-12-24 08:40 — PH2 obtained; near-duplicates looked at
- **PH2:** the author named the Kaggle copy `athina123/ph2dataset` as the source. It was downloaded with the author's token; no licence or terms had to be accepted. It is an unofficial copy that states no licence.
  - `ph2dataset.zip`: 424,765,398 bytes, sha256 `03e79a7e…`.
  - All 200 images of the benchmark's list are there, all different, as RGB bitmaps of about 767 x 575 pixels, and there are no extra images. The archive holds two identical copies of each image.
  - The official file is no longer available, so the copy cannot be compared with it.
  - PH2 arrived before the freeze, so its hashes go into `features.json` like the others (decision 8 is not needed). Its predictions stay private (decision 7).
- **Near-duplicates:** 106 (Derm7pt-D), 57 (Derm7pt-C) and 108 (PAD) images are within the registered distance. No flagged pair correlates above 0.97 (64 x 64 grey, best of 8 orientations). The six closest pairs, looked at without labels, show different lesions. The rule seems to find look-alikes and not copies. The registered analysis without the flagged images is reported all the same.
- **Correction to 08:18:** A78 already had every unmodified training image, so only the ViT-B/16 blocks with a disc were missing.

## 2026-12-24 09:42 — features, reproduction and selection done; nothing scored
- **Reproduction:** A84's T5 on ISIC 2019, bias 1, split 1, fitted again: same setting, same validation scores for the whole grid, same weights, and the same 6,181 test scores (AUROC 0.811). The largest difference is 0 (`reproduction.json`).
- **Near-duplicates with PH2:** 27 of its 200 images are within the registered distance; no pair correlates above 0.89. One Derm7pt-D image has distance 0, but it shows a different lesion.
- **Images without a lesion mask:** 3 (all Derm7pt-C). Their crop is the whole image.
- **Training rows:** 11,955 training images (2,166 melanomas) and 1,989 validation images (384 melanomas) with a valid disc place, the same for all eight classifiers.
- **Selection:** one of the 15 settings of T5 on ViT-B/16 did not converge and could not be chosen. T5 on PanDerm-L and N0 on both encoders chose C = 30, the end of A84's grid. The grid is registered and stays.

## 2026-12-24 09:43 — scored once, statistics, report
- `choices.json` pushed and verified (commit `52968f0`). All four collections were scored once, 09:42:37 to 09:43:04, and no number was shown before the last one was done.
- P1 fails, P2 passes. See `REPORT.md`. Every AUROC was recomputed with scikit-learn from the raw scores: the same.
- **Fresh clone of `25512a7`** (reading files of this machine's data folders blocked): `results.csv`, `measures.csv`, `verdict.json` and `TABLES.md` rebuilt identical, the hashes of the prediction files agree, 11 tests pass.
- **Time and spend:** 08:18 to 09:47 UTC, about 1.5 h; machine total US$8.70, so about US$0.24 of the US$3 limit. Nothing is running.
