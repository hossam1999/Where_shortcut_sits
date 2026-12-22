# A76 — PanDerm's standard classifier against T4 in the disc test on HIBA and MSKCC (PDLOC-20261222-v1)

Registered by the author on 2026-12-22 (UTC), before any PanDerm-probe fit or score on the A74 folds or renders. Not edited after the first fit; later facts go to `STATUS.md` here.

## 0. What was known when this was written
- A74 is complete. T4's AUROC here is known: HIBA 0.900 clean, 0.901 outside, 0.901 inside; MSKCC 0.786, 0.787, 0.785. T0, a different head on PanDerm features trained on biased data,
  is known too: HIBA 0.753 outside, 0.649 inside; MSKCC 0.474, 0.295.
- On BCN20000, PAD-UFES-20 and HAM10000 the PanDerm probe with the disc inside scored 0.387, 0.542 and 0.476 against T4's 0.882, 0.915 and 0.961. The direction is therefore expected.
- For these reasons this is an **added comparison, not a confirmatory test**. Every row is marked "*". A74's results and verdicts do not change.

## 1. Question
Under the A74 disc test, how does the classifier of PanDerm's paper (Yan et al., Nature Medicine 2025), trained as they train it, compare with T4 on identical images?

## 2. Data
Exactly A74's: images, exclusions, groups, five folds, masks, placements, disc assignment and clean arrays, checked against the hashes in `results/extensions/loc_confirm_20261222/choices.json`.
Per fold k: test k; training = the same three training folds as T4. PanDerm's released code does not use the validation part for this probe, so neither do we.

## 3. PanDerm's classifier
- Released PanDerm-L weights and code (fd7a807): `get_encoder("PanDerm_Large_LP")`, its own transform (Resize 256, CenterCrop 224), one view, `forward_features(x, is_train=False)`.
- `train_linear_probe` with its defaults (max_iter 1000; its own cost rule, features × classes / 100 = 20.48; no tuning) on the whole, unmasked image.

| Name | Trained on |
|---|---|
| **P-in** | A74's biased training images, disc inside |
| **P-out** | the same images, disc outside |
| **P-clean** | the same images without any disc |
| **P-3v** (control) | clean, disc-inside and disc-outside copies of every training image, as T4 |

- **T4:** A74's saved test predictions. No refit.
- **Parity check first:** on the released splits and original files, the probe must give 0.9492 (HIBA) and 0.7583 (MSKCC) within 0.005 of `results/final/step3_gate_*.json`. If not, stop.

## 4. Analysis
- AUROC per fold, equal-weight mean of five folds. 10,000 paired draws, A74's bootstrap and seed (20261222), groups resampled within folds, at least 9,900 valid draws.
- **Primary, one per dataset, k = 2:** T4 − P-in, both scored with the **disc inside**, reversed assignment. "T4 higher" if the lower end of the 97.5 % interval is above 0; "T4 lower" if the upper end is
  below 0; otherwise "not separated".
- **Secondary, 95 % intervals, no verdict:**
  - T4 − P-out, disc outside;
  - **T4 − P-clean on clean images**;
  - T4 − P-clean with the disc inside and outside;
  - **T4 − P-3v**: clean, inside, outside;
  - P-3v − P-in, disc inside;
  - location loss of each classifier (P-in and P-out from their own heads at both positions).
- The outside and P-3v contrasts are repeated on A74's visible-disc subset.

## 5. Wording fixed now
- If "T4 higher" on both: "Trained on the same biased images, PanDerm's standard classifier lost discrimination when the disc lay inside the lesion, whereas T4 kept it, in both cohorts." If on one, name both.
- **Never** "T4 beats PanDerm" without the test named: **T4 uses PanDerm's encoder**, so the comparison is between ways of training a classifier on it.
- Always stated: PanDerm's classifier was not designed to resist shortcuts, and T4 was given clean and marked copies and the disc's presence label.
- If T4 and P-3v are not separated, the report says that the gain over P-in is explained by training on the three versions, not by T4's erasure or consistency parts.
- If P-clean is higher than T4 on clean images, that is reported in the same paragraph as the primary result.

## 6. Rules
- Order: parity → features → fits → freeze (weights and hashes pushed) → score once per dataset behind a marker → report. No other arm, setting or subset is tried.
- Private: images, features, weights, per-image predictions. Only aggregates are committed.
