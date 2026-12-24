# A85 — External benchmark: train on ISIC 2019, test on four other collections (EXTBENCH-20261224-draft)

**DRAFT, not registered. Nothing may be downloaded, fitted or scored until section 6 is decided by the author and this file is replaced by `PROTOCOL.md`.**

## 1. Question
Does T5, trained on ISIC 2019 only, work on collections it never saw, and how does it compare with published methods on the same benchmark?

## 2. Benchmark (EPVT, MICCAI 2023; also PLDG, TMI 2025, and APDG, MICCAI 2026)
- **Training and validation:** ISIC 2019, Bissoto's trap set bias 0, split 1 (12,360 and 2,057 images in EPVT). No image of a test collection is used for training, settings or thresholds.
- **Tests, each once:** Derm7pt dermoscopic (872), Derm7pt clinical (839), PAD-UFES-20 (531, EPVT's subset), PH2 (200). Counts as in EPVT; any difference is reported.
- **Measure:** AUROC per collection and the plain mean of the four, as in the papers.

| Published mean (%) | Derm7pt-D | Derm7pt-C | PAD | PH2 | Mean | Source of the number |
|---|---|---|---|---|---|---|
| ERM (ViT-B/16) | 81.24 | 71.61 | 82.62 | 83.06 | 79.63 | EPVT Table 1, recorded in `third_party/epvt/SOURCE.md` |
| EPVT | 83.69 | 73.96 | 86.67 | 91.91 | 84.11 | the same |
| PLDG | | | | | 83.68 | PLDG Table I, the same file |
| **APDG** | to be read | to be read | 87.55 | 93.28 | **85.77** | `docs/CANDIDATE_SCREEN.md`; mean from a search extract. **Check in the paper before registration.** |

## 3. Classifiers
- **T5** by the recipe of A84 (version V3), **T4**, **reweighting alone** and **N0** (plain linear classifier), all on frozen PanDerm-L.
- **The same four on the ViT-B/16 (ImageNet) that EPVT used.** Without them, a higher score than APDG could come from the dermatology encoder alone.
- Settings by the validation rule of A84. Lesion masks for the crop from the U-Net trained on HAM10000 and ISIC 2018; its use on clinical photographs is a known weak point.

## 4. Tests
- **P1:** mean AUROC of T5 (PanDerm-L) above 0.8577: lower limit of its 97.5 % interval. The published value has no paired predictions, so this is a comparison with a number.
- **P2:** T5 minus N0, both on PanDerm-L, mean of the four collections > 0, 97.5 % interval. This is the test of the method.
- Descriptive: every classifier on every collection; T5 on ViT-B/16 against 0.8577; T5 minus T4 and minus reweighting; accuracy, sensitivity and specificity at the validation threshold.

## 5. Known before the test
- P1 may pass because of the encoder. If N0 on PanDerm-L also passes, the text must say so.
- P2 may fail: at bias 0 the artifacts are not made extreme, and T5 was built for strong links. T5 was slightly below T4 on PAD-UFES-20 in A84.
- An earlier model of this project, trained on Derm7pt clinical images, did not beat the PanDerm probe there (0.890 against 0.867, interval including 0; accuracy 79.8 % against 83.3 %).
- The benchmark measures transfer to new collections and not resistance to artifacts.

## 6. Reporting: TO BE DECIDED BY THE AUTHOR BEFORE REGISTRATION
- **Option A (recommended).** Won or lost, all four collections are reported. If P1 and P2 pass: a main table. Otherwise: one sentence in the limitations and one supplementary table.
- **Option B.** The study is not run. The paper keeps its present sentence that T5 has not been tested on new images.
- Not offered: running it and leaving out a loss. The paper presents T5 as its best method against natural artifacts and says that a test on new images is needed. A known result on new images would make that sentence misleading.

## 7. Open points
- PH2 and Derm7pt: source, licence and the author's approval; near-duplicates of both with ISIC 2019.
- APDG's own training set and encoder, from the paper.
