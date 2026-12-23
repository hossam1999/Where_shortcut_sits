# A80 — Final outputs for the manuscript, before the machine is destroyed (FINALOUT-20261223-v1)

Registered by the author on 2026-12-23 (UTC), before any output below exists. **Descriptive only.** The scores of every study used here are already known, so nothing here is a new test, no verdict is drawn, and every row is marked "*". No setting is chosen using a test score.
After this job the machine is destroyed. Whatever is not pushed is lost.

## Part 1 — Save the per-image predictions
- **The author changes one earlier rule for this job:** per-image predictions of A74, A75, A76, A77, A78 and A79 are committed, so that every number can be recomputed later.
- Allowed columns only: public image ID, study, split or fold, model, training condition, test condition, label, score, bootstrap group as an **anonymous number**. No patient ID, age, sex, site or other clinical field, no path, no image.
- `results/predictions/<study>/*.csv.gz`, scores as saved (at least 6 significant digits), each file under 50 MB, at most 100 MB in all, with a README (columns, row counts, sha256, the script and commit that made them).
- Check: from the committed files alone, recompute every primary contrast of A74 to A79 and compare with the reports (exact, or within 1e-6 if rounded). Push the check.
- Also commit the frozen classifiers only if they are under 20 MB in all; otherwise list their hashes. Never commit PanDerm or other third-party weights, features or masks.

## Part 2 — Nine diagnoses on BCN20000: accuracy with intervals
The predictions of the nine-class models were made on an earlier machine and no longer exist. The committed files give exact accuracies but no intervals and no confusion matrix.
- **Refit at frozen settings, nothing selected:** the PanDerm-L probe (R0), WZ (clean images, whole image and crop) and T4-9-Z, on the released split and the five lesion-disjoint splits. Settings: `results/extensions/multiclass_final/t4z/seal.json`, and `choices` in
  `results/extensions/overnight_20261221/p1_results.json` for WZ. Code: `scripts/extensions/multiclass_final/` and the scripts of the overnight study. Data: PanDerm's public BCN20000 table and the ISIC 2019 images; lesion masks from the U-Net of A74.
- **Acceptance, per model:** weighted F1 within 0.02 of the committed value in every split and within 0.01 for the mean of the lesion-disjoint splits. A model that fails is reported as "not reproduced", and only its committed point values are used. Settings are never changed to pass.
- **Outputs:** accuracy, balanced accuracy, weighted and macro F1, per-class recall and precision, with 95 % intervals (lesions resampled, crossed with splits as before; 10,000 draws, seed 20261227); paired differences T4-9-Z − R0, WZ − R0 and T4-9-Z − WZ for accuracy; row-normalised and raw confusion
  matrices per model; accuracy and weighted F1 of WZ and T4-9-Z with the disc inside and outside (reversed test, as before).
- Expected accuracy from the committed files: released 0.772 (R0), 0.846 (WZ), 0.858 (T4-9-Z); lesion-disjoint 0.664, 0.690, 0.692.

## Part 3 — Binary accuracy and curves
- For every classifier of A74, A76, A77 (split 1 to 5), A75, A79 (main design) on its test conditions: accuracy, balanced accuracy, sensitivity, specificity, PPV and NPV with 95 % intervals, at **two thresholds**: 0.5, and the threshold that maximises balanced accuracy on that model's own **validation** set.
  If validation scores were not saved, recompute them from the frozen classifiers. If a validation set carries the training bias, say so in the table.
- ROC and precision-recall curves as aggregate points (at most 200 per curve), mean over folds on a common grid.
- Calibration on unmodified images for T4 and the PanDerm probe on HIBA and MSKCC: Brier score, expected calibration error (10 equal-count bins) and the bin points.

## Part 4 — Example photographs with the models' scores
Real test images, rendered exactly as the classifiers saw them.
- **Licence first:** only images whose ISIC metadata say CC-0 or CC-BY. Record ID, licence, attribution and diagnosis of each. No other image may be pushed.
- **Disc (HIBA and MSKCC, marked in the reversed test, disc visible at both positions):** for each dataset one melanoma and one other lesion. For each: unmodified, disc outside, disc inside, and the masked view of each.
- **Natural hair (A79):** for hair inside and hair outside, one melanoma and one other lesion: the photograph and its masked view.
- **Selection rule, no hand picking:** within each cell, rank eligible images by how close their change in score (masked classifier trained inside, disc inside minus outside; for hair, the difference between the classifiers trained with hair inside and outside) is to the cell's median, and
  take the first three. All three are pushed, so the author can choose for legibility only. The rank is recorded.
- For every image and version, the melanoma score of the masked classifier trained inside, the one trained outside, and T4 (disc) or whole-image erasure (hair).
- Files: PNG, longer side at most 900 px, no text drawn on them, lesion outline as a separate file. At most 120 files and 40 MB. `results/extensions/final_outputs_20261223/examples/`, with `examples.csv`.

## Part 5 — Descriptions of the test populations
Aggregates only: for each data set, the number of images, lesions and patients, the diagnoses, and age, sex and body-site distributions where public metadata give them. For A79 the same by hair group. No cell below 5 is shown.

## Rules
- Order: Part 1, then 4, 3, 5, then 2 (longest). Push each part when done.
- New spend at most US$2. If the forecast is higher, finish Parts 1, 3, 4 and 5 and ask.
- `REPORT.md` lists every output with its file. The last entry in `STATUS.md` says, after a fresh clone of the branch was checked against the hashes, what exists only on the machine. The author destroys the machine.
