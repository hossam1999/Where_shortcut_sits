# A88 — Last checks: mask against whole image at weaker links, pasted hair with the main encoder, a disc without a link at test (LASTCHK-20261224-v1)

Registered on 2026-12-24 (UTC), before any feature, fit or score of this study. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. Asked for by several readers of an internal mock review. **This is the last experiment of the paper.** Every image was used before: every row is "*".

## 0. What is known
- HIBA, link 90/10 (seed 0): mask − whole image = +0.110 with the disc outside in training and test, −0.046 with it inside. Interaction of the masked classifier, mean of five assignments: 0.035 at 60/40, 0.095 at 70/30, 0.205 at 80/20, 0.389 at 90/10. **Not known:** any whole-image classifier at a weaker link, or at 90/10 with another assignment.
- Pasted hair (`docs/PREREGISTRATION_REVIEW2.md`, R2; 860 ISIC 2019 photographs, 156 melanomas, DINOv2 ViT-B/14 at 518 pixels): mask − whole image = +0.178 outside, −0.075 inside, difference 0.253. **Not known:** any other encoder on these images. With natural hair, DermLIP did not show the location difference in the first design and did in A79 / A81.
- **The authors may lose here:** the pasted-hair result may not hold with PanDerm-L or DermLIP. The paper then says so in the abstract, where the DINOv2 result now stands.

## 1. Part 1 — weaker links, HIBA (CPU, features exist)
- Whole-image classifiers B1-in and B1-out exactly as in A83, Part 1 (features, folds, grid, selection, ties), at training links 60/40, 70/30, 80/20 and 90/10 with the five disc assignments of A83, Part 2 (seeds 0 to 4), and at 50/50 as a check. Test always reversed 10/90. The masked classifiers are A83's committed ones.
- Check: 90/10 with seed 0 equals A83's B1 (tolerance 1e-6).
- **Family W, four tests, 98.75 % intervals, two-sided, mean of five assignments:** mask − whole image with the disc **inside** in training and test, and with the disc **outside** in both, at 60/40 and at 70/30.
- Descriptive: the same at 50/50, 80/20 and 90/10; the gain outside minus the gain inside at every link; range and SD over the assignments.

## 2. Part 2 — pasted hair, other encoders (GPU)
- The 860 photographs, donors, operations, positions, folds (`FOLD_SEED` 20260928) and five presence seeds of the first study, rebuilt with its own code (`scripts/run_transplant.py`, `src/wtss/transplant.py`). The rebuilt placements must equal `results/review2/transplant/isic_dino518/placements.csv` in donor, operation, pixel count and both overlaps (tolerance 1e-4). At most 5 photographs may differ; otherwise stop this part and report.
- Hair masks: the open files of Wegley et al. (`artifact_masks`, hair and ruler channel), as in `docs/DATA_MANIFEST.md`, only if they can be downloaded without a login or licence click. If not, this part is not run and that is reported.
- **Check of the rebuild:** the DINOv2 result is repeated first; its difference must be within 0.02 of 0.253. If not, stop this part and report.
- Encoders: **PanDerm-L** and **DermLIP PanDerm-B**, features of the masked and of the whole image with the recipes of A79 and A81 for hair (central square). Linear head, choice of C and use of the clean validation images as in the first study.
- **Family P, two tests, 97.5 % intervals:** (gain from masking with the hair outside) − (gain with the hair inside) on the reversed test, for PanDerm-L and for DermLIP.
- Descriptive, 95 %: both gains and all absolute AUROC for the three encoders; correlated test and images without hair; how many pasted instances contain ruler ticks is **not** judged.
- Bootstrap here by lesion group (the first study resampled images and seeds); the DINOv2 intervals are recomputed the same way.

## 3. Part 3 — a disc without a link at test (CPU, descriptive only)
- The saved classifiers A1-in, A1-out, B1-in and B1-out of A83 / A74 (HIBA) and A86 (BCN20000, PAD-UFES-20, HAM10000), refitted at their recorded settings if no head was saved.
- New test: every test photograph carries the disc with probability 50 %, independent of the label (hash of the image name, one assignment), once inside and once outside. AUROC, 95 % intervals. It shows the cost when the link disappears and is not reversed.

## 4. Part 4 — stronger regularization for the trap sets (CPU, descriptive only)
- A87 found the best AUROC at the smallest C of its grid. Here N1 and RW-all are fitted at C = 0.01, 0.03 and 0.1 in both benchmarks and scored on the reversed test. **No setting is chosen from this and no reported value of A87 changes**; it is a table that shows whether reweighting stays above erasure below the old grid.

## 5. Analysis and wording
10,000 paired bootstrap draws (at least 9,900 valid), seed 20261224, by patient (HIBA, PAD-UFES-20), lesion (BCN20000, HAM10000, pasted hair, ISIC 2019) or image (ISIC 2018). Interval type: percentile.

| Result | Text |
|---|---|
| W, inside: interval includes 0 or is below 0 at both links | "Masking gave no benefit with the disc inside at weaker links either" |
| W, inside: above 0 at a link | "At [link], masking helped slightly even with the disc on the lesion"; the abstract and conclusions keep the limit to a strong link |
| W, outside: above 0 | "Masking also protected at weaker links" ; includes 0: "no protection was shown at [link]" |
| P above 0 for an encoder | "With hair pasted into the same photographs, masking helped more outside than inside with [encoder]" |
| P includes 0 or below 0 | "This was not shown with [encoder]", in the abstract if the pasted-hair result stays there |

## 6. Reporting
One supplementary table per part, won or lost. Parts 1 and 2 also in the main text. This holds whatever the outcome.

## 7. Order and rules
1. Inventory: which features, heads, images and masks are here. Parts 1, 3 and 4 do not wait for Part 2.
2. Tests on made-up data: equal classifiers give 0; the assignment at 50 % is independent of the label; rebuilt placements are compared before any feature; shuffled test labels change no setting.
3. Feature hashes pushed; selection; `choices.json` pushed and verified on the remote; each part scored once behind a start marker; report.
4. All parts are run and reported whatever the first shows. No other link, encoder, seed, C or data set after a score. A failed setting is excluded; an arm with no usable setting is reported as failed.
- Committed: code, tests, aggregates, hashes, per-image predictions with A80's column whitelist in `results/predictions/A88_last_checks/`. No images, masks, pasted pixels or features.
- Outputs: `results/extensions/last_checks_20261224/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/last_checks/`.
