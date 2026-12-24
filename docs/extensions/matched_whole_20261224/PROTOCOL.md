# A86 — Masking against the whole image on equal features in three more data sets, and single remedies on disc-biased training (MATCHEDWHOLE-20261224-v1)

Registered on 2026-12-24 (UTC), before any feature, fit or score of this study. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. This is the last planned experiment of the paper. It was requested by all five readers of an internal mock review.

## 0. What is known
All images were used before, so every row is "*". Known, with the disc at the same position in training and test (reversed AUROC):

| Data set | Position | Mask (A1) | Whole image, **other** features (A0) |
|---|---|---|---|
| BCN20000 | inside / outside | 0.450 / 0.852 | 0.387 / 0.521 |
| PAD-UFES-20 | inside / outside | 0.424 / 0.855 | 0.542 / 0.572 |
| HAM10000 | inside / outside | 0.655 / 0.951 | 0.476 / 0.757 |

On HIBA with equal features (A83): mask − whole image = +0.110 outside, −0.046 inside (99.17 % interval −0.095 to 0.002). T0 (whole image, correlated single view) at its worse position: 0.525, 0.569, 0.733. Balanced single view (C2): 0.875, 0.908, 0.956.
Not known: any whole-image classifier with the mask's own features in these three data sets; erasure alone or reweighting alone on disc-biased training in any data set.
**The authors may lose here:** with the disc inside, the mask may turn out better than the whole image in some data sets. The paper then says so.

## 1. Part 1 — mask against whole image, equal features
- Images, splits, groups, disc places, presence, renders and tests exactly as for the saved A1 classifiers: BCN20000 (five lesion-disjoint splits), PAD-UFES-20 (one patient split), HAM10000 (the corrected am. 16 rows and partition only).
- New classifiers **B1-in** and **B1-out** in each data set: `ablate.Arm("A1")` with the features of A1 (`v8feats`, PanDerm-L, class token and mean patch token over the last four layers, 8 views), but view `"whole"` instead of `"masked"`. Grid, selection metric, ties and thread count as for A1 in that data set.
- A1 is not refitted for a result; its saved predictions are used. A refit that reproduces them (tolerance 1e-9) is a check.
- **Family M, six tests, 99.17 % intervals (Bonferroni), two-sided:** AUROC(A1) − AUROC(B1) on the reversed test, disc **inside** in training and test, and disc **outside** in training and test, in each of the three data sets.
- Descriptive, 95 %: unmodified images; the other position at test for each classifier where its render exists (BCN20000 and PAD-UFES-20); location loss and interaction of B1 and the difference of the interactions; the share of discs at least half visible to the encoder (A74's rule), and family M on those images only.

## 2. Part 2 — one remedy at a time on disc-biased training
- Training rows, features (W blocks), head, grid and validation sets exactly as for **T0** of A8 (each training image once, disc linked 90/10, position fixed by the hash rule), in the same three data sets.
  - **E0 = T0 + within-class LEACE** on the artifact labels that T2 uses (disc present or not; in BCN20000 also its natural labels), same eligibility rule.
  - **R0 = T0 + training weights** by the raking rule of A83 (RW-all) on the same labels.
- Selection for both: the same rule as T0 (mean of inside and outside validation AUROC in the training environment). Validation carries the training link, so it may not favour the remedy; this is stated with the result.
- **Family R, six tests, 99.17 % intervals, two-sided:** E0 − T0 and R0 − T0 on the reversed AUROC at the worse disc position, in each data set. The worse position is found again for each classifier in every bootstrap draw.
- Descriptive, 95 %: each position; R0 − E0; E0 and R0 minus the balanced single view (C2) and minus T4; unmodified images.

## 3. Analysis
10,000 paired bootstrap draws (at least 9,900 valid), seed 20261224; groups as before: BCN lesion within split, PAD patient, HAM lesion; split means with equal weight. Two families, each adjusted for six tests; nothing else is adjusted.

## 4. Wording
| Family M, disc inside | Text |
|---|---|
| Interval above 0 | "In [data set], masking still helped with the disc on the lesion, although it lost most of its discrimination" (the second half only if A1 is below its unmodified AUROC by 0.10 or more) |
| Includes 0 | "In [data set], no benefit of masking was shown" (not: "no difference") |
| Below 0 | "In [data set], masking was worse than the whole image" |

- "Masking gave no benefit" stays a general statement only if no data set has an interval above 0 with the disc inside. Otherwise the abstract, results and conclusions name where it helped and where it did not.
- Disc outside: the claim that masking protects is kept for a data set only if its interval is above 0.

| Family R | Text |
|---|---|
| Above 0 | "[Erasure / reweighting] alone also reduced the harm of the disc in [data set]" |
| Includes 0 | "was not shown to help" |
| Below 0 | "made it worse" |

- The heading "Balanced copies helped against the disc, label erasure against natural artifacts" is changed if E0 or R0 is above T0 in two or more data sets.

## 5. Reporting
All twelve tests go into one supplementary table, won or lost, and the main text states the results of family M in the abstract or the results section. This holds whatever the outcome.

## 6. Order and rules
1. Inventory and hashes of reused files. A missing file is rebuilt by its original script, never replaced by a similar one. A1 (six cells) and T0 (three data sets) reproduced from saved predictions before any new score.
2. Tests on made-up data: identical classifiers give 0; equal weights give T0 back; no eligible label makes E0 equal T0; shuffled test labels change no setting.
3. Whole-view features; hashes pushed; count of images changed by the disc.
4. Selection, `choices.json` pushed and verified on the remote, both parts scored once behind a start marker, report.
5. Both parts are run and reported whatever the first shows. No other data set, encoder, arm, weight rule or setting after a score. A failed setting is excluded; an arm with no usable setting is reported as failed.
- HIBA, the second registered cohort and natural hair are not part of this study.
- Committed: code, tests, aggregates, hashes, per-image predictions with A80's column whitelist in `results/predictions/A86_matched_whole/`. No images, masks or features.
- Outputs: `results/extensions/matched_whole_20261224/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/matched_whole/`.
