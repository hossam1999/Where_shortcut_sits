# A83 final checks: status

All times are UTC. Every row of this study is "*".

- 2026-12-23 18:41 — **Inventory, reproduction, tests, features done. No fit and no score exists yet.**
  - Reused files: all hashes equal those frozen by A74, A77, A79 and A81 (`inventory.json`). Committed numbers reproduced from `results/predictions/`: A74 (HIBA), A79, A75, A77; 31 numbers, largest difference below 1e-9.
  - Tests: 15 of 15 pass. They found one fault before any use: after the cut, rescaling lifted large weights above the limit again. Corrected.
  - New features: PanDerm-L, whole view, HIBA clean / disc inside / disc outside, 1,219 images each; hashes in `features.json`. The features change exactly where the disc is at least partly inside the encoder's centre crop: 1,206 images with the disc inside the lesion, 782 with the disc outside. For 437 of 1,219 images the outside disc is cropped away completely, so the whole-image classifier never sees it. This is A74's known crop limit; the visible-disc rows are there for it.
  - Metadata snapshot: sha256 `faee5ce229c9923914b0ea5ffb7c069eae3d2e19730849f42abd1a2a68d99134` (the same file as in `mskcc_diagnosis_20261223`); all 12,687 images of the main design are in it.
  - Spend: US$6.23 for the machine when A82 and A83 started. Forecast for both: about US$0.50 to 0.80, limit US$2.

## How open points of the protocol were read (written before any weight, fit or score)
1. **Weights and standardisation.** Weights enter the loss only. The feature standardisation stays N0's (unweighted, on the training images used).
2. **Part 2, links.** Each image keeps the random number that A74 used for training and validation; only the threshold changes with the link. The 50/50 to 90/10 sets are therefore nested. The test set uses A74's reversed rule with the seed of the assignment.
3. **Raking.** One round is one pass over all margins, then the cut. It ends when every share is within 1e-6 of its target or after 200 rounds. What remains is reported, not repaired. A category that no image of a group has is left out of that group's target; the balance rule then sees the difference.
4. **RW-all** uses the artifact labels of each benchmark's own files (seven in ISIC 2018, eight in ISIC 2019) and the existing eligibility function (at least 3 images with and 3 without the artifact in each label).
5. **DRO-hair.** Groups start with equal weight. Fifty times: fit to the optimum from the last solution, then multiply each group's weight by exp(0.01 x its mean loss). One last fit with the final weights.
6. **LLR-hair.** The saved N0 classifier is the head fitted on the training set. Its standardised features are kept and a new linear layer is fitted on validation images. It uses the hair labels of the validation images; no other method does.
7. **Balance rule.** One standardised difference per category of each of the five variables, inside each label, hair against no hair; the denominator uses the unweighted shares. A fold fails if any limit is missed in the training or reversed test set of either position. The estimate still uses all five folds.
8. **Body site** is the first level of ISIC's site field. Anogenital region, and no entry, count as other or unknown.
9. **Correlated test sets** of A79 get weights by the same rule (descriptive only). The clean set has no hair and is not weighted or scored.
10. **Visible discs** (Part 1): A74's list. It is committed as extra rows of the new predictions, so that the table can be rebuilt.

## Progress
- 2026-12-23 18:43 — **Part 4: the balance rule fails in all five folds, so C5 has no verdict (protocol section 5). Known before any Part 4 score.**
  - Reason: after raking, the largest standardised difference is above 0.15 in every training and reversed test set (0.20 to 0.90 in training, 0.55 to 1.38 in the reversed test sets). The other two limits are met everywhere: effective sample size at least 90 % of the images, 54 to 98 melanomas.
  - Why: the 90/10 link leaves very few images in the smaller groups: 16 to 19 melanomas without hair in each training set, 5 to 10 melanomas with hair in each reversed test set. In 76 of the 157 categories above the limit, one side has no image at all, so no weight can balance them.
  - Nothing is changed: no other limit, category or weight rule. The descriptive numbers of Part 4 are still computed and reported, with the remaining differences in `balance.csv`. They do not show that age, sex and body site are balanced.
  - One engineering fix: the metadata reader (pandas and pyarrow versions clash) now calls pyarrow directly. No rule changed.
- 2026-12-23 18:52 — **Selection is running (3 processes of 4 threads); no test set is scored.** The 90/10, seed 0 selection gave A74's settings and classifier weights again (all ten classifiers equal by hash), and equal weights gave the frozen N0 classifiers back bit for bit in the first splits.
  - ISIC 2018, RW-all: in the melanoma images of splits 1 and 2 the raking does not reach every margin within 200 rounds (largest remaining difference 0.09 of the images), because some artifact combinations are missing there. The weights are used as the rule gives them.
  - ISIC 2018, LLR-hair: the smallest validation group has 6 melanomas without hair in split 1, so its new head is fitted on 24 images there. It is reported as it is.
  - Publish, statistics and tables were rehearsed on random scores in a scratch copy. Part 4's fold means of the bootstrap draws are committed as aggregates, so that its intervals can be rebuilt without any weight per image.
  - DRO-hair is the slowest part (51 fits per setting). Forecast: selection ends about 21:30, everything pushed about 22:00; new spend for A82 and A83 about US$0.6 to 0.8.
- 2026-12-23 19:54 — **Selection finished and frozen; no test set is scored.** 70 tasks, 370 selections, no failed setting and no failed baseline.
  - Equal weights gave every frozen classifier back bit for bit: N0 in all ten splits of Part 3, M0 and N0 in all ten hair sets with PanDerm-L.
  - ISIC 2018, RW-all: in all five splits the raking of the melanoma images stops after 200 rounds with a remaining difference of 0.09. In ISIC 2019 it reaches every margin in 7 or 8 rounds.
  - ISIC 2018, LLR-hair: the four validation groups have only 5 to 11 images each, so its cross-validation scores (0.95 to 1.0) are not reliable. In ISIC 2019 they have 93 to 114.
  - The queue script ended with exit code 1 only because its last line prints a list of failures that does not exist. All 70 result files are complete.
- 2026-12-23 19:55 to 19:56 — **Scored once per part** after `choices.json` was verified on the remote (sha256 `52704df8…`). Private score files: part 1 `a85c4d24…`, part 2 `fcb58078…`, part 3 `ce4af5cc…`, part 4 `7957f9fd…`.
- 2026-12-23 20:02 — **Statistics, predictions and report done.** A second run gave identical statistics for all four parts. After scoring, one descriptive script was added (`fc_artifact_check.py`, artifact labels only) to explain LLR-hair's 0.983 in ISIC 2018; it changes no result.
- 2026-12-23 20:08 — **Fresh clone from GitHub (`75489fa`), private data blocked:** A83's statistics and tables rebuilt identically (Part 4 from the committed draws), A81 identical, the 45 primary numbers of A74 to A79 and all nine-class tables of A80 recomputed and equal, A82's PDF has its recorded hash. A80's own checker refuses any file added after it, so it was run with the later folders A81 and A83 left out of its file list; its code was not changed and all 182 files it lists are unchanged.
  - Spend for A82 and A83: US$0.27 (machine total US$6.50), limit US$2.
