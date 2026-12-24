# A87 — Settings chosen without any image that carries the test link (RETUNE-20261224-v1)

Registered on 2026-12-24 (UTC), before any fit or score of this study. Registration of record; not edited after the first fit on real labels. Later facts go to `STATUS.md` here. No new image, feature, method or encoder. It was requested by four of five readers of an internal mock review.

## 0. Why, and what is known
- In the ISIC 2018 trap sets the released validation images (154 per split) come from the reversed test file and carry the **test** link. All settings of erasure alone (N1), reweighting alone (RW-all), T4 and T5 were chosen on them. A84's balanced validation score removed that link only in part (raking stopped with a remaining difference of 0.19 to 0.52 in four of five splits).
- Known test AUROC (mean of five splits): ISIC 2018: N1 0.686, RW-all 0.815, T4 0.689, T5 0.837; T4 with the balanced validation score 0.626. ISIC 2019, bias 1: N1 0.726, RW-all 0.746, T4 0.724, T5 0.800.
- **The authors may lose here:** all ISIC 2018 values may fall, and the lead of reweighting over erasure may shrink or vanish. The paper then says so.
- Every image was used before: every row is "*".

## 1. New rule for the settings: training images only
- **CV rule:** five folds inside the training images of each split, stratified by label; images of one lesion stay together where a lesion ID exists (ISIC 2019), byte-identical files stay together; seed 20261224. The released validation images are not used at all.
- For each setting: fit on four folds exactly as the method is defined (standardisation, erasure map and training weights estimated on those four folds only), score the fifth.
- **Score:** weighted AUROC on the held-out fold, weights by the raking rule of A83 and A84 applied to that fold's natural artifact labels; mean over five folds. For T4 and T5 also averaged over the unmarked, inside and outside copies, as in A84.
- Highest mean score wins; ties go to the smaller lambda, then the smaller C. A failed setting is excluded. Then one refit on all training images of the split.
- Grids unchanged: C in {0.3, 1, 3, 10, 30}; lambda in {0.01, 0.1, 1} for T4 and T5.

## 2. Classifiers
| Data | Classifiers with the CV rule |
|---|---|
| ISIC 2018 trap sets, splits 1 to 5 | N0, N1, RW-all, T4, T5 (V3) |
| ISIC 2019 trap sets, bias 1, splits 1 to 5 | N0, N1, RW-all |

T4 and T5 are not repeated on ISIC 2019: their validation images there carry the training link, not the test link, and the fits are large. PanDerm-L features, frozen code of A75, A77, A83 and A84.

## 3. Tests
**Family of three, 98.33 % intervals (Bonferroni), two-sided, reversed test, mean of five splits:**
- **P1:** RW-all − N1, ISIC 2018.
- **P2:** RW-all − N1, ISIC 2019.
- **P3:** T5 − RW-all, ISIC 2018.

**Descriptive, 95 %:** every classifier under the CV rule beside its published value; T4 and T5 minus our CPT run (its settings were also chosen on images with the test link; stated with the result); **the test AUROC of N1 and RW-all at every C of the grid** in both benchmarks, so that a reader sees how much the choice matters; chosen settings; per split.

Bootstrap: 10,000 paired draws (at least 9,900 valid), seed 20261224; ISIC 2018 one weight per image across splits, ISIC 2019 one weight per lesion group.

## 4. Wording
| P1 and P2 | Text |
|---|---|
| Both above 0 | "Reweighting did better than erasure in both benchmarks, also when settings were chosen on training images only" |
| One includes 0 | the claim is kept only for the other benchmark |
| One below 0 | "Erasure did better in [benchmark]" ; the general claim is withdrawn |

| P3 | Text |
|---|---|
| Above 0 | the lead of T5 over reweighting alone is kept |
| Otherwise | "the lead of the reweighted method over reweighting alone in ISIC 2018 depended on the choice of settings" |

If T4 minus CPT includes 0 under the CV rule, the paper says that no lead over CPT was shown with these settings.

## 5. Reporting
- One supplementary table with all values, old and new, won or lost. The main text and the abstract give the **new** ISIC 2018 values for erasure, reweighting and T5; the first values stay in the table.
- The registered results of A75, A83 and A84 are not changed or deleted.

## 6. Order and rules
1. Inventory and hashes of reused features and tables. N1, RW-all, T4 and T5 of split 1 (ISIC 2018) and N1, RW-all of split 1 (ISIC 2019) are reproduced at their recorded settings (AUROC within 1e-6 of the committed predictions; otherwise report the difference; above 0.005 stop and ask).
2. Tests on made-up data: folds never mix training and held-out rows; no validation or test file is opened by the selection code; equal weights give N0 back; shuffled test labels change no setting.
3. Selection, `choices.json` pushed and verified on the remote, one scoring behind a start marker, report. The every-C table is computed in the same scoring step.
4. No other rule, grid, fold number, seed or classifier after the first score.
- Committed: code, tests, aggregates, hashes, per-image predictions with A80's column whitelist in `results/predictions/A87_retune_isic/`. No images, masks or features.
- Outputs: `results/extensions/retune_isic_20261224/`, `REPORT.md` and `STATUS.md` here, code in `scripts/replication/extensions/retune_isic/`.
