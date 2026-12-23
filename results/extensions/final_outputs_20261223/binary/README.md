# Accuracy measures, curves and calibration (A80 Part 3)

All rows are descriptive ("*"). Script: `scripts/replication/extensions/final_outputs/fo_binary.py`, from the committed files in `results/predictions/` only.

| File | Content |
|---|---|
| `measures.csv` | accuracy, balanced accuracy, sensitivity, specificity, PPV, NPV with 95 % intervals, per classifier, test condition and threshold |
| `thresholds.csv` | the validation threshold of every classifier and split, with the size of its validation set |
| `curves.csv.gz` | ROC (x = 1 - specificity, y = sensitivity) and precision-recall (x = recall, y = precision), 200 points, mean over splits |
| `calibration.csv`, `calibration_bins.csv` | Brier score, expected calibration error and bin points on unmodified images, HIBA and MSKCC, five test folds pooled |

- **Thresholds.** `0.5`: predicted probability above 0.5 (CPT: logit difference above 0). `validation`: highest balanced accuracy on the classifier's own validation set. The column `validation_carries_training_link` says whether that set has the same artifact link as training. Where it does, the threshold was chosen under the shortcut and may not suit the reversed test.
- **Average.** Each measure is computed per test split and then averaged (CPT: over three seeds first).
- **Intervals.** 10,000 draws with each study's own bootstrap unit and seed. No interval is given when fewer than 9,900 draws are defined, or when a measure is undefined in a split (PPV without any positive call).
- **Positive class.** Melanoma, except MSKCC, where it is PanDerm's `binary_label` (melanoma and part of the carcinomas). PPV and NPV depend on the share of positives in these test sets.
- **Check.** Balanced accuracy, sensitivity and specificity at 0.5 of A74 equal that study's report, estimates and intervals.
