# A83 — Four checks asked for in the mock review (FINALCHK-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any feature, fit or score of this study exists. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. This is the last planned experiment of the paper.

## 0. What is known
All images were used before, so every row is "*". Known: all results of A74 to A81, among them, for HIBA with PanDerm-L, masked AUROC 0.467 (disc inside at training and test) and 0.904 (outside at both); the PanDerm probe, a whole-image classifier with other features, 0.542 and 0.766; natural hair, interaction 0.507 (mask) and 0.368 (whole image); trap sets, erasure alone 0.686 (ISIC 2018) and about 0.725 (ISIC 2019, bias 1).
Not known: any whole-image classifier with the mask's own features on the disc; any location result with a link other than 90/10 or with another random assignment; any reweighting baseline on our features; any hair result balanced for age, sex and site.
MSKCC is not used. All fits use frozen PanDerm-L features and the existing head code on the CPU.

## 1. Primary family: six tests, 99.17 % intervals (Bonferroni)
| Test | Question | Contrast |
|---|---|---|
| **C1** | Does masking protect when the disc was outside? | HIBA, disc outside at training and test: AUROC(mask) − AUROC(whole image) > 0 |
| **C2** | Does masking help when the disc was inside? | HIBA, disc inside at training and test: AUROC(mask) − AUROC(whole image), two-sided |
| **C3** | Does the effect need a very strong link? | HIBA, link 70/30: interaction I of the masked classifier > 0 |
| **C4a, C4b** | Is erasure better than balancing the training data? | ISIC 2018 and ISIC 2019 (bias 1): AUROC(erasure alone, N1) − AUROC(RW-all) > 0 |
| **C5** | Does the hair effect survive balancing for age, sex and site? | ISIC 2019 hair, weighted design: I of the masked classifier M0 > 0 |

## 2. Part 1 — whole image against mask, same features (C1, C2)
- HIBA exactly as in A74: images, folds, disc places, assignment, renders, tests. New classifiers **B1-in** and **B1-out**: `ablate.Arm("A1")` with the same feature recipe (`v8feats`, class token and mean patch token over the last four layers, 8 views), but view `"whole"` instead of `"masked"`. Same grid, selection and ties. A1-in and A1-out are not refitted; their committed predictions are used.
- Descriptive: both losses and I of B1; I(A1) − I(B1); clean AUROC; the same with only the discs that are at least half visible to the encoder in both positions (A74's rule); balanced accuracy, sensitivity and specificity at 0.5.

## 3. Part 2 — link strength and random assignment (C3)
- HIBA, masked features of A74 (no new feature). Training and validation link: 50/50, 60/40, 70/30, 80/20, 90/10 (positive / other). The test stays reversed at 10/90, the same rule as A74.
- Five random assignments of the disc for each link: seeds 0 (A74's) and 1 to 4, for training, validation and test together. Folds are not changed. Selection as in A74 for each fit.
- **I at 70/30** is the mean over the five seeds of the fold-mean I. Bootstrap draws patients with the same weights for all seeds and links.
- Descriptive: I and both losses at each link with intervals; the spread over seeds; 90/10 with seed 0 must equal A74 (0.41725, tolerance 1e-6) before any other number is read.

## 4. Part 3 — balancing baselines on the same features (C4)
- Clean images, PanDerm-L W blocks, splits, natural artifact labels and head of A75 (ISIC 2018, five splits) and A77 (ISIC 2019, bias 1, five splits). Only the training weights or the training rows differ from N0:
  - **RW-all:** training weights by raking (iterative proportional fitting) so that inside each label every artifact label has the same weighted frequency as in the whole training set; label totals unchanged; weights cut at 20 times the mean, then raked again, at most 200 rounds. Artifacts with fewer than 3 images in a label are left out, as in the existing eligibility rule.
  - **RW-hair:** the four groups label × hair get equal total weight.
  - **SUB-hair:** the same four groups cut to the size of the smallest (seed 20261223).
  - **DRO-hair:** group distributionally robust logistic loss on the same four groups, exponentiated group weights with step 0.01, full-batch L-BFGS between updates, 50 updates.
  - **LLR-hair:** last-layer retraining: head fitted on the training set as N0, then a new head fitted on the validation images only, on the four groups cut to equal size, C from the grid by 5-fold cross-validation inside the validation set.
- C ∈ {0.3, 1, 3, 10, 30} by validation AUROC as for N0 and N1 (except LLR-hair). N0, N1 and T4 are not refitted; saved predictions are used. A method that cannot be fitted by its rule is reported as failed, not replaced.
- Descriptive: every baseline, N0, N1 and T4 with intervals, per split; N1 minus each baseline; T4 minus each baseline.

## 5. Part 4 — hair balanced for age, sex and body site (C5)
- Training, validation and test images of A79's main design, unchanged. Added: weights. Inside each set and each label, images with and without hair are raked to the same margins (the set's pooled margins in that label) for: source, lesion-area bin (A79's cuts), age (below 40, 40 to 59, 60 and above, unknown), sex (female, male, unknown), body site (head and neck; trunk; upper extremity; lower extremity; other or unknown). Weights are cut to 0.1 to 10 times the mean and raked again; hair rates per label stay 90/10 or 10/90.
- Age, sex and site come from ISIC's public metadata snapshot (`snapshots/ISIC_metadata.parquet`); record its sha256. They are never committed per image.
- Classifiers M0 and N0 with PanDerm-L, A79's features and grid, fitted with the weights as sample weights; weighted validation AUROC for selection; weighted test AUROC.
- **Balance rule:** after raking, every absolute standardised difference in the training and reversed test sets must be 0.15 or less, and the effective sample size at least 25 % of the images and 20 melanomas with weight in every reversed test set. A fold that fails is reported; if more than one fold fails, C5 has no verdict.
- Descriptive: I of N0; I(M0) − I(N0) (0.139 before weighting); M0 − N0 with hair inside and outside; **AUROC of M0 trained and tested with hair outside** (0.549 before weighting: if it rises, part of that failure came from age, sex or site); the same weights with the DermLIP and DINOv2 features of A81.

## 6. Analysis and wording
- Estimators, groups and draws as in A74 (Part 1, 2), A75 and A77 (Part 3) and A79 (Part 4); 10,000 draws (at least 9,900 valid); weights of Part 4 are fixed inside the bootstrap.

| Test | Interval above 0 | Includes 0 | Below 0 |
|---|---|---|---|
| C1 | "With the disc outside, masking protected the classifier compared with the whole image" | "No protection was shown, even with the disc outside"; the paper's claim that masks protect is withdrawn for the disc | "Masking was worse with the disc outside"; same consequence |
| C2 | "With the disc inside, masking still helped" ; the text then says that masking reduced but did not remove the reliance | "With the disc inside, masking gave no benefit" | "With the disc inside, masking made the classifier worse" |
| C3 | "The effect was also present with a weaker link (70/30)" | "The effect was not shown at 70/30"; the abstract names the 90/10 link | reversed, reported as such |
| C4 | "Erasure was better than balancing all artifacts by weights in [benchmark]" | "Erasure and balancing were not separated" | "Balancing was better than erasure"; the paper recommends balancing there |
| C5 | "The hair effect remained after balancing age, sex and body site" | "The hair effect was not shown after balancing"; the hair claim leaves the abstract | reversed, reported as such |

## 7. Order and rules
1. Inventory and hashes of reused files; A74's, A79's, A75's and A77's committed numbers reproduced from `results/predictions/` before any new score.
2. Tests: raking on made-up tables; equal weights give N0 and M0 back; identical classifiers give 0; shuffled test labels change no setting.
3. Whole-image features of Part 1; hashes pushed. Everything else is CPU work and may run side by side.
4. Selection, `choices.json` pushed and verified on the remote, each part scored once behind a start marker, report.
5. All parts are run and reported whatever the first shows. No other link, seed, baseline, weight rule or encoder after a score. Failures and nulls stand in the same table as gains. Nothing of A74 to A82 is changed.
- Committed: code, tests, aggregates, balance tables, hashes, per-image predictions with A80's column whitelist in `results/predictions/A83_final_checks/`. No images, masks, features, weights, age, sex or site per image.
- Outputs: `results/extensions/final_checks_20261223/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/final_checks/`.
