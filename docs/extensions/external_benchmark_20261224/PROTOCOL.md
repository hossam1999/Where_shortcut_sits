# A85 — External benchmark: train on ISIC 2019, test on four other collections (EXTBENCH-20261224-v1)

Registered on 2026-12-24 (UTC), before any download, feature, fit or score of this study. It replaces the draft of the same day. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. **One run, each test collection scored once.**

## 1. Questions
1. Does T5, trained on ISIC 2019 only, reach a higher mean AUROC than the best published result on this benchmark (APDG, MICCAI 2026)?
2. Does the method itself help on new collections, or only the encoder?

## 2. Benchmark (EPVT, MICCAI 2023; PLDG, 2025; APDG, MICCAI 2026)
- **Training and validation:** ISIC 2019, Bissoto's trap set **bias 0, split 1** (`alceubissoto/artifact-generalization-skin` @ 54b20fbc; EPVT counts 12,360 and 2,057). No test image, label or statistic is used for training, settings, thresholds or feature scaling.
- **Tests:** Derm7pt dermoscopic (872), Derm7pt clinical (839), PAD-UFES-20 (531, the benchmark's subset), PH2 (200). Image lists and labels: the files of the benchmark's public repositories if they are there; otherwise the rule stated in EPVT, written to `STATUS.md` before the freeze. Every difference in counts is reported, no image is dropped for another reason.
- **Measure:** AUROC for melanoma per collection, and the plain mean of the four.

Published values, ROC-AUC in %, copied by the author from Table 1 of APDG:

| Method | Derm7pt-D | Derm7pt-C | PAD | PH2 | Mean |
|---|---|---|---|---|---|
| ERM | 81.42 | 69.81 | 77.96 | 91.50 | 80.17 |
| DRO | 82.55 | 72.86 | 80.02 | 84.97 | 80.10 |
| MMLD | 79.60 | 69.00 | 88.80 | 81.30 | 79.68 |
| DoPrompt | 82.38 | 71.61 | 83.81 | 91.33 | 82.06 |
| SelfReg | 82.49 | 74.82 | 79.93 | 91.03 | 82.07 |
| EPVT | 83.25 | 74.52 | 87.41 | 92.53 | 84.43 |
| PLDG | 83.69 | 72.03 | **89.92** | 89.09 | 83.68 |
| **APDG** | **83.89** | **78.34** | 87.55 | **93.28** | **85.77** |

## 3. Classifiers
- **T5** by the frozen recipe of A84 (version V3: three copies, weights by artifact labels, consistency, two lesion-crop blocks), **T4**, **RW-all** and **N0** (plain linear classifier on unmodified images). All on frozen PanDerm-L.
- **The same four on the ViT-B/16 (ImageNet) encoder of A78.** The published methods train an encoder of this type; ours stays frozen.
- Settings: grids of A84; for all four classifiers the balanced validation AUROC of A84 on the validation images of ISIC 2019.
- Artifact labels: Bissoto's inferred labels (above 0.6), as in A77 and A84. They are used for training and validation images only.
- Lesion masks: the U-Net of A84, also for clinical photographs. If it finds no lesion, the crop is the whole image. The number of such images is reported.

## 4. Tests
**Primary, family of two, 97.5 % intervals:**
- **P1:** mean AUROC of T5 (PanDerm-L) over the four collections **> 0.8577**. The published value has no paired predictions; it is treated as a fixed number and its own spread is unknown.
- **P2:** T5 − N0, both on PanDerm-L, mean over the four collections **> 0**.

**Descriptive, 95 %:** every classifier on every collection and the mean; every published value beside ours; T5 on ViT-B/16 against 0.8577; T5 − T4 and T5 − RW-all on both encoders; N0 on PanDerm-L against 0.8577; accuracy, balanced accuracy, sensitivity and specificity at 0.5 and at the validation threshold; the results without near-duplicates.

Intervals: 10,000 bootstrap draws (at least 9,900 valid) within each collection, by patient, lesion or case where an identifier exists, otherwise by image; the same draws for all classifiers.

## 5. Wording
| Result | What may be written |
|---|---|
| P1 passes | "T5 exceeded the best published mean on this benchmark", always with: published numbers, other encoder and training |
| N0 on PanDerm-L is also above 0.8577 | the same sentence adds: "a plain classifier on the same encoder did as well", unless P2 passes |
| P2 passes | "The method improved transfer to new collections" |
| P1 not passed, estimate above 0.8577 | "not separated from the best published mean" |
| Estimate below 0.8577 | "below the best published mean" |
| Any collection where a published method is higher | named |
- The benchmark measures transfer to new collections and not resistance to artifacts.

## 6. Reporting (author's decision, before registration)
**All four collections are reported, won or lost.**
- P1 and P2 pass: a main table and the abstract may mention it.
- Otherwise: one sentence in the limitations of the main text and one supplementary table with all four collections. Nothing in the abstract.
- The sentence "a test on new images is needed" is changed in either case.

## 7. Known before the test
- P1 may pass because of the encoder. P2 may fail: at bias 0 the artifact links are weak, and T5 was built for strong ones.
- T5 was slightly below T4 on PAD-UFES-20 in A84 (models trained there), and the version V3 was chosen in A84 with PAD-UFES-20 validation images among six sets. PAD-UFES-20 is therefore new for these models, but not for the design of the method. Derm7pt and PH2 played no part in it.
- An earlier model of this project, trained on Derm7pt clinical images, did not beat the PanDerm probe there (0.890 against 0.867, interval including 0; accuracy 79.8 % against 83.3 %).
- PanDerm's published source list names none of the four collections; part of its data is private.

## 8. Order and rules
1. Data. Derm7pt images: the Kaggle copy the author approved before. PAD-UFES-20: the files of A84. PH2: a source that needs no login or licence click; otherwise ask the author. Hashes recorded; perceptual-hash near-duplicates between the four tests and ISIC 2019 counted before the freeze (Hamming distance 8 or less).
2. Tests on made-up data; no test label is read before the freeze. A84's T5 on ISIC 2019, bias 1, split 1 is reproduced first.
3. Features, hashes pushed. Selection for all eight classifiers, `choices.json` pushed and verified on the remote.
4. Each collection scored once behind a start marker, all four before any number is looked at, then the report.
5. After the first score: no new classifier, setting, list, crop rule, encoder or collection.
6. If a collection cannot be obtained, the mean of four is not reported, P1 has no verdict, and the others are reported singly.
- Committed: code, tests, aggregates, hashes, `choices.json`. Per-image predictions only for collections whose licence allows it, with neutral image numbers for PAD-UFES-20 and Derm7pt. No images, masks, features or patient data.
- Outputs: `results/extensions/external_benchmark_20261224/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/external_benchmark/`.
