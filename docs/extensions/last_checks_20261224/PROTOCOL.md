# A88 — Last checks: mask against whole image at weaker links, a disc without a link at test, stronger regularization (LASTCHK-20261224-v2)

Registered on 2026-12-24 (UTC), before any feature, fit or score of this study. **Version 2 of the same day, written before the task was given to the machine:** the pasted-hair part of version 1 is removed (section 2) and the unbiased ISIC 2019 test is added to Part 4. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. Asked for by several readers of an internal mock review. **This is the last experiment of the paper.** Every image was used before: every row is "*".

## 0. What is known
- HIBA, link 90/10 (seed 0): mask − whole image = +0.110 with the disc outside in training and test, −0.046 with it inside. Interaction of the masked classifier, mean of five assignments: 0.035 at 60/40, 0.095 at 70/30, 0.205 at 80/20, 0.389 at 90/10. **Not known:** any whole-image classifier at a weaker link, or at 90/10 with another assignment.
- **Searched before registration, so that nothing is repeated:** no earlier study of this repository has a whole-image classifier at a weaker link on HIBA, a test with an unlinked disc, or erasure alone and reweighting alone below C = 0.3 or on the unbiased ISIC 2019 test (A77 scored only N0, T3, T4 and a published method there).
- **The authors may lose here:** with the disc inside, masking may help a little at weaker links; reweighting may lose its lead on the unbiased test. The paper then says so.

## 1. Part 1 — weaker links, HIBA (CPU, features exist)
- Whole-image classifiers B1-in and B1-out exactly as in A83, Part 1 (features, folds, grid, selection, ties), at training links 60/40, 70/30, 80/20 and 90/10 with the five disc assignments of A83, Part 2 (seeds 0 to 4), and at 50/50 as a check. Test always reversed 10/90. The masked classifiers are A83's committed ones.
- Check: 90/10 with seed 0 equals A83's B1 (tolerance 1e-6).
- **Family W, four tests, 98.75 % intervals, two-sided, mean of five assignments:** mask − whole image with the disc **inside** in training and test, and with the disc **outside** in both, at 60/40 and at 70/30.
- Descriptive: the same at 50/50, 80/20 and 90/10; the gain outside minus the gain inside at every link; range and SD over the assignments.

## 2. Pasted hair: not run
Version 1 planned to repeat the pasted-hair study with PanDerm-L and DermLIP. It was removed because the answer would not add to what is known: the control of the first study (`docs/PREREGISTRATION_REVIEW3.md`, R5) showed that neutral tissue pasted in the same way gives 0.204 of the 0.253, so by its registered rule the result is not attributed to the hair but in large part to the pasting. Natural hair has already been tested with all three encoders (A79, A81), and pasted hair as an unseen mark with PanDerm-L in BCN20000 (X1, A9).

## 3. Part 3 — a disc without a link at test (CPU, descriptive only)
- The saved classifiers A1-in, A1-out, B1-in and B1-out of A83 / A74 (HIBA) and A86 (BCN20000, PAD-UFES-20, HAM10000), refitted at their recorded settings if no head was saved.
- New test: every test photograph carries the disc with probability 50 %, independent of the label (hash of the image name, one assignment), once inside and once outside. AUROC, 95 % intervals. It shows the cost when the link disappears and is not reversed.

## 4. Part 4 — stronger regularization for the trap sets (CPU, descriptive only)
- A87 found the best AUROC at the smallest C of its grid. Here N1 and RW-all are fitted at C = 0.01, 0.03 and 0.1 in both benchmarks and scored on the reversed test. **No setting is chosen from this and no reported value of A87 changes**; it is a table that shows whether reweighting stays above erasure below the old grid.
- The classifiers N0, N1 and RW-all of A87 (ISIC 2019, bias 1, split 1, settings of A87) are also scored on the **unbiased test set** of that benchmark (the one A77 used), where artifacts and diagnosis are not linked by selection. AUROC and RW-all − N1 with 95 % intervals. A reversed test can reward over-correction; this one cannot in the same way.

## 5. Analysis and wording
10,000 paired bootstrap draws (at least 9,900 valid), seed 20261224, by patient (HIBA, PAD-UFES-20), lesion (BCN20000, HAM10000, ISIC 2019) or image (ISIC 2018). Interval type: percentile.

| Result | Text |
|---|---|
| W, inside: interval includes 0 or is below 0 at both links | "Masking gave no benefit with the disc inside at weaker links either" |
| W, inside: above 0 at a link | "At [link], masking helped slightly even with the disc on the lesion"; the abstract and conclusions keep the limit to a strong link |
| W, outside: above 0 | "Masking also protected at weaker links" ; includes 0: "no protection was shown at [link]" |
| Unbiased test: RW-all − N1 above 0 | "also on an unbiased test"; includes 0 or below 0: said beside the main result |

## 6. Reporting
One supplementary table per part, won or lost. Part 1 also in the main text. This holds whatever the outcome.

## 7. Order and rules
1. Inventory: which features and heads are here.
2. Tests on made-up data: equal classifiers give 0; the assignment at 50 % is independent of the label; shuffled test labels change no setting.
3. Selection; `choices.json` pushed and verified on the remote; each part scored once behind a start marker; report.
4. All parts are run and reported whatever the first shows. No other link, seed, C or data set after a score. A failed setting is excluded; an arm with no usable setting is reported as failed.
- Committed: code, tests, aggregates, hashes, per-image predictions with A80's column whitelist in `results/predictions/A88_last_checks/`. No images, masks or features.
- Outputs: `results/extensions/last_checks_20261224/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/last_checks/`.
