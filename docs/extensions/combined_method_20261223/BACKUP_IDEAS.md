# Backup ideas, written before any A84 score exists (2026-12-23, UTC)

Not a registration. A84 allows no second attempt on its test sets. Each idea below would need its own registration and a test on data that no earlier method of this project was scored on in this way. Sources were read as search summaries only; read the papers before use.

| Order | Idea | Why it fits | Source |
|---|---|---|---|
| 1 | No new method: recommend balanced copies for artifacts that can be added, and reweighting for natural artifacts | Supported by results that exist; no new test | A83, paper |
| 2 | Better artifact labels for the weights | On ISIC 2019 the labels are inferred and reweighting gained 0.021 over erasure; on ISIC 2018 they are manual and it gained 0.129. DermArtifactDB gives reviewed labels for seven artifacts in ISIC 2019, PH2 and Derm7pt | Zenodo 10.5281/zenodo.18324962; Front Big Data 2026, 1866430 |
| 3 | Reweighting plus a weighted dependence penalty (MMD) between scores and artifact labels | Made for artifact labels that exist only in training; the follow-up paper handles many labels | Makar et al., AISTATS 2022; Zheng and Makar, NeurIPS 2022 |
| 4 | Joint subspace estimation instead of LEACE | Separates the artifact from the diagnosis direction, so less diagnostic signal is lost | Holstege et al., ICML 2024 |
| 5 | Fine-tuning the encoder with the same weights | Larger possible gain; more GPU time; the paper's comparison with frozen features no longer applies | general |

**Not to do:** averaging models or changing settings after seeing the A84 test scores; last-layer retraining on the ISIC 2018 validation images (0.983 in A83, because those images carry the test link).

**Possible new test:** models trained on the ISIC 2019 trap sets, tested without any refit on Derm7pt (and PH2) with the artifact labels of DermArtifactDB. Both collections are small; Derm7pt images were used once in this project for another task, never with artifact labels. Licence and overlap with ISIC 2019 must be checked first.
