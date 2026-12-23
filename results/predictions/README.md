# Per-image predictions of studies A74 to A79

Committed under Part 1 of `docs/extensions/final_outputs_20261223/PROTOCOL.md` so that every number can be recomputed. Public ISIC image IDs, labels and scores only: no patient ID, clinical field, path or image.

Made by `scripts/replication/extensions/final_outputs/fo_predictions.py` (commit of the repository before this file: `d338871`). `fo_check.py` recomputes every primary contrast from these files; its result is `recomputed_primary_contrasts.csv`.

| Column | Meaning |
|---|---|
| image | public ISIC image ID |
| study | A74 to A79 |
| split or fold | released split, or cross-validation fold used as test set |
| model | classifier, named as in the study's report |
| train_condition | what differed in training (mark position, seed, bias, encoder) |
| test_condition | test set or image version |
| label | 1 melanoma, 0 any other diagnosis; **except MSKCC (A74, A76)**, where 1 is PanDerm's `binary_label`: 1,194 of the 2,386 positives are melanoma, the others are mostly basal and squamous cell carcinomas |
| score | as saved: probability of melanoma; for CPT the logit difference (0 is probability 0.5) |
| group | bootstrap unit as an anonymous number. The numbers follow the sort order of the original names, so the published bootstrap draws are reproduced. One numbering for A74 and A76 per data set, one for A77 and A78, one for A79. Without this column the unit is the image |

In A74 and A76, whether a test image carries the disc in the versions "disc inside" and "disc outside" follows from its ID (with the suffix `.JPG`) and label: `wtss.synthetic.presence_vector(ids, labels, 0, "test_rev")`. In A79 an image appears once per test set it belongs to.

| File | Rows | Images | sha256 |
|---|---|---|---|
| `A74_loc_confirm/HIBA.csv.gz` | 17,066 | 1,219 | `8018c3ff860c10aeef2b708a10287d5669e31ccf409076340e689a833048c4c9` |
| `A76_panderm_loc/HIBA.csv.gz` | 14,628 | 1,219 | `b11db4c7030ec0206b3a193f5742e5f6cd35112339355b88518076aa61a5d0f9` |
| `A74_loc_confirm/MSKCC.csv.gz` | 95,452 | 6,818 | `ac4294390ceb1aff24df2ff6abd7915ec5046f57d3151a194a49b0be11513cbe` |
| `A76_panderm_loc/MSKCC.csv.gz` | 81,816 | 6,818 | `3702be2341d81ab7422afe6b1b6ec780af8b070a5a987af2df3aad3c3f4ed037` |
| `A75_cpt/isic2018_traps.csv.gz` | 36,462 | 975 | `c225247a870d6f2c49e7597865e51a36c13ebff6557f4bc0bf7ff173f7e9f9be` |
| `A77_natural19/isic2019_traps.csv.gz` | 233,406 | 8,726 | `c44f442baba2ab4e8097c47e688e396406db4256e9fa3803de69e74c96a63797` |
| `A78_same_encoder/isic2018_traps_cpt_encoder.csv.gz` | 9,270 | 975 | `eec21ae45882256d533f975468ea0bf23935f62f40a2a510551d959fd45730c7` |
| `A78_same_encoder/isic2019_traps_epvt_encoder.csv.gz` | 18,543 | 6,181 | `378af5257deed5ba474a3100cf2e6eae08fc0ea4acd6e7505e271dd136f62efb` |
| `A79_hair_location/main_design.csv.gz` | 180,460 | 12,594 | `db40127bd727b85a8d31d3eac405b8728f94caa6f52950466cb091edb026a77a` |
| `A79_hair_location/source_design.csv.gz` | 148,000 | 9,458 | `f3dff10efd8e49123f1fdb33594fe7572e8f8c64d53040910355f95e72386a08` |
| `A79_hair_location/nocorner_design.csv.gz` | 111,690 | 8,160 | `b2e9b94a97f9cc9626673117a79c091531f54a915fd9de95dab0118a1f6d33c8` |
| `A79_hair_location/part_b_isic2018_traps.csv.gz` | 6,180 | 975 | `2989fd43a19b6029b1e34cc70da944bd7df17c8a85ffb9c23a4013b7f5cd09ad` |

The fitted classifiers are 74 MB in all, above the 20 MB limit, so only their hashes are kept (`classifier_hashes.json`). A74's classifiers were refitted at scoring and never stored; their weight hashes are in that study's `choices.json`.
