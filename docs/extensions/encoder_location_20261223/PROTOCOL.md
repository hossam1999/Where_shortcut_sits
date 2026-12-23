# A81 — Does the location effect hold with other encoders? (ENCLOC-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any feature, fit or score of this study exists. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here.

**Read Addendum 1 at the end first: MSKCC is dropped from this study and the primary family is four tests, not six.**

## 0. Why, and what was known when this was written
- The paper's location tests (A74: disc on HIBA and MSKCC; A79: natural hair on ISIC 2019) use one frozen encoder, PanDerm-L. A reader can ask whether the finding belongs to masking or to that encoder.
- **PanDerm-L results are known:** interaction 0.417 (HIBA), 0.558 (MSKCC), 0.507 (hair).
- **Earlier results with the two encoders tested here, all known:**
  - DermLIP, disc on PAD-UFES-20 (`results/extensions/a7_a8_pad/p4_dermlip_masked.csv`): the masked classifier trained and tested with the disc inside had a reversed AUROC of 0.314 (0.820 on clean images); trained and tested outside, 0.839. The interaction was not computed. A positive result is therefore
    expected for the disc.
  - Natural hair, other design (`results/review2/`): masking helped more with hair outside than inside with DINOv2 (difference +0.147). **With DermLIP this difference vanished.** A null or smaller effect of DermLIP on hair is therefore possible, and it will be reported like any other result.
- HIBA, MSKCC and ISIC 2019 images have been used and marked in this project. Every row is "*". This is a test of robustness to the encoder, not of new images.

## 1. Question
For the masked classifier, loss = AUROC(mark outside) − AUROC(mark inside) on the reversed test, and **I = loss(trained inside) − loss(trained outside)**.

**Primary, family of six (2 encoders × 3 data sets), 99.17 % intervals (Bonferroni): I > 0.**

## 2. Encoders (both frozen, released weights, nothing fine-tuned)
| Name | Weights | Kind |
|---|---|---|
| **DL** | DermLIP PanDerm-B, `redlessone/DermLIP_PanDerm-base-w-PubMed-256` (12 blocks, 768) | dermatology, image-text; the encoder of the earlier null result |
| **DINO** | DINOv2 ViT-L/14, `dinov2_vitl14` from the official torch hub (24 blocks, 1,024) | general, no dermatology data chosen for it |

- Record the sha256 of both weight files. Input: each encoder's own released transform for DL; for DINO the PanDerm transform (resize 256, centre crop 224, ImageNet mean and standard deviation), as in `v8feats.encoder("dino")`.
- **Access to DL.** The repository is gated on Hugging Face. If the weights are not on the machine, ask the author for access before anything else, and run DINO meanwhile. No other DermLIP model is used without the author's written decision, taken before any A81 score, and then the report names the change.
- No other encoder, layer set, pooling, crop, view count or resolution is tried, whatever the result.

## 3. Part D: the disc on HIBA and MSKCC (A74 with another encoder)
- Everything from A74 is reused unchanged: images after exclusions, groups, folds, lesion masks, disc places, assignment, renders (each checked against its audited hash), reversed tests.
- Classifiers A1-in and A1-out, `ablate.Arm("A1")`, masked view only. Features: `v8feats.run(None, "dl" or "dino", ["masked"], ...)`, i.e. the class token and the mean patch token averaged over the last four layers, mean of 8 views. This is the recipe of A74 with only the encoder changed.
- Selection as in A74: α ∈ {0.5, 1}, C ∈ {0.3, 1, 3, 10, 30}, validation AUROC at the classifier's own training position; same ties and failure rule. PanDerm-L's chosen settings are not carried over.
- No T4, no T0, no neutral fill.

## 4. Part H: natural hair (A79 with another encoder, main design only)
- Everything from A79's main design is reused unchanged: hair groups, folds, strata, training, validation and test sets, lesion masks.
- Classifiers **M0** (masked, no erasure; primary) and **N0** (whole image, no erasure; descriptive), each trained with hair inside and with hair outside.
- Features, four blocks, mean of 8 views: DL as in `scripts/replication/final/dlsame.py` (mean patch token after blocks 8, 9 and 11, and the image embedding of `encode_image`); DINO: mean patch token after blocks 15, 18 and 21, and the class token after the final norm. Head and selection as in A79, C ∈ {0.3, 1, 3, 10, 30}.
- No second design, no M1, N1 or T4.

## 5. Analysis
- Estimators as in A74 and A79: AUROC per fold, equal-weight mean over folds; 10,000 paired draws over the same groups with the same seeds (20261222 for Part D, 20261226 for Part H), so that draws are shared with the PanDerm-L results. At least 9,900 valid draws, else no verdict.
- **Before scoring, the statistics code must reproduce PanDerm-L's three published interactions from `results/predictions/` to 1e-9.**
- **Uninformative rule:** if a masked classifier's AUROC on clean images has a 95 % interval that reaches 0.5, that encoder and data set is reported as "uninformative" beside its result. It still counts in the family.
- **Wording fixed now** (E = encoder):

| Result | What may be written |
|---|---|
| 99.17 % interval above 0 | "The location effect also appeared with E in [data set]" |
| includes 0 | "The location effect was not confirmed with E in [data set]" |
| below 0 | "With E, the interaction was reversed in [data set]" |
| All four disc tests above 0 | "For the added disc, the effect did not depend on the encoder tested" |
| Any disc test not above 0 | The main claim for added marks is limited to the encoders and data sets where it held, in the abstract as well |
| Both hair tests above 0 | The hair claim may be made for three encoders |
| Any hair test not above 0 | The abstract says for which encoders the effect held with natural hair |

- **Descriptive "*" rows, 95 % intervals:** every AUROC (reversed inside and outside, clean); both losses; per-fold I; I(PanDerm-L) − I(E), paired, from the committed predictions; Part H: I of N0, M0 − N0 with hair outside and inside, and their difference (the quantity of the earlier null); MSKCC with only melanomas
  as positives, as in `scripts/replication/extensions/mskcc_diagnosis/by_diagnosis.py`; balanced accuracy at 0.5.

## 6. Always stated with the results
- MSKCC's positive class is skin cancer (half melanoma), not melanoma.
- The pretraining data of DermLIP may include public dermatology images, so its encoder may have seen some of these images. DINOv2's web data cannot be checked.
- Part H keeps every limit of A79: hair and rulers share one mask channel; site, age and sex are not balanced; hair near an edge can lie outside the encoder's crop.
- DermLIP PanDerm-B and PanDerm-L come from the same research group, so they are not fully independent.

## 7. Order and rules
1. Inventory: reused files present and equal to their recorded hashes; weights and their hashes; cost forecast.
2. Tests: only the encoder changes (same images, places, folds and sets as A74 and A79, by hash); I = 0 for identical classifiers; shuffled test labels change no setting; for each encoder, view 0 equals its plain forward pass.
3. Features for both encoders, hashes pushed. CPU fits of one part may run beside GPU extraction of the next.
4. Selection → `choices.json` for all six tests, pushed and verified on the remote → each test scored **once** behind a start marker → report. If DL is waiting for access, DINO may be frozen and scored first; DL's protocol stays as it is.
5. All six are run and reported whatever the first shows. Failures and nulls stand in the same table as gains.
6. Nothing of A74 to A80 is recomputed, refitted or edited.
- **Commit:** code, tests, aggregates, counts, hashes, and per-image predictions in `results/predictions/A81_encoder_location/` with A80's column whitelist (public image ID, study, fold, model, conditions, label, score, anonymous group; the same group numbers as A74 and A79). No images, masks, features, weights or tokens.
- Outputs: `results/extensions/encoder_location_20261223/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/encoder_location/`.

## Addendum 1 — 2026-12-23 (author's decision; the machine had not received this study, and no A81 feature, fit or score exists)
- **MSKCC is dropped from A81.** Everything above that names MSKCC does not apply, including the melanoma-only row of section 5. Nothing is extracted, fitted or scored on MSKCC with the new encoders.
- **Reason.** Its released binary label does not agree with ISIC's public metadata: of 4,432 test images labelled negative, 373 are listed as malignant (316 basal cell carcinoma, 52 squamous cell carcinoma, 5 melanoma in situ), and only half of the positive images are melanoma.
- **Known when this was decided:** PanDerm-L's results on MSKCC (interaction 0.558; 0.551 with melanoma as the only positives; 0.560 without the 373 images). No result of the new encoders on any data set.
- **Primary family is now four:** 2 encoders x (HIBA disc, ISIC 2019 hair). Intervals are **98.75 %** (Bonferroni), and "99.17 %" above reads "98.75 %".
- **Wording table:** "All four disc tests above 0" reads "both disc tests (HIBA, two encoders) above 0", and the sentence that may then be written is "For the added disc in HIBA, the effect did not depend on the encoder tested". The other rows stay.
- Section 5's reproduction check covers PanDerm-L's HIBA and hair interactions.
- **A74's files are not changed.** Later the same day the author also removed MSKCC from the paper, for the same reason and after its results were known. The paper says that the registration covered a second cohort, that it was excluded after scoring, and why; the results stay in this repository
  (`docs/extensions/loc_confirm_20261222/REPORT.md`, `results/extensions/mskcc_diagnosis_20261223/`). Reports of A81 say that MSKCC was left out and why.
