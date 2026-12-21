# ISICX-20261221 — ISIC matched-baseline extension (POST HOC, EXPLORATORY)
Frozen 2026-12-21 ~12:12 UTC, after the preflight check of the saved aggregates and before any new paired contrast or interval was computed.
These ISIC trap sets have already informed earlier development decisions, so every result here is exploratory.
Limits: CPU only; saved predictions only; 45 min; USD 0.15; USD 27 cumulative.

## Inputs (hashes in agg/preflight.json)
- T4 (T4B-20261220-v1 private predictions, cbd1–5.npz).
- PCBM family (Original, Remove, Retrain, Reweight) and CBDebug: P16, cbdebug_scores.csv.gz, seeds 1–3.
- DISC and ERM: P8, scores_test.csv.gz, rule "their", one run each.
- CBDebug-pipeline split CSVs.
- The P8 DISC partition is rebuilt with P8's split() rule. It was validated in preflight:
  - the ordered validation and test rows of the CBDebug pipeline match exactly;
  - DISC and ERM's saved rows equal DISC's test partition in every set.
- The P8 published-value gate **FAILED** (published DISC 0.551 / ERM 0.364; reproduced 0.489 / 0.507). That finding is preserved.

## Priority 1 (full ISIC): five trap-set splits, 618 test images each, 975 unique images
- AUROC per split. Three-seed methods: AUROC per seed, then the seed mean within each split (predictions are never averaged).
- Equal-weight mean over the 5 splits.
- Contrasts: T4 − Original / Remove / Retrain / Reweight / CBDebug.

## Priority 2 (common test intersection): per split, CBDebug-pipeline test ∩ DISC test
- 464 images per split, with checks on labels, test membership, no train/validation overlap in either pipeline, and no duplicates.
- Contrasts: T4 − DISC / ERM / CBDebug / Original / Reweight.
- This comparison never establishes superiority over DISC's published 0.551.

## Statistics
- 20,000 paired bootstrap draws (bench.weights, seed 20261221): one multinomial weight per unique image id, shared across splits, seeds, methods and both priorities. The trap sets stay fixed.
- AUROC is recomputed with exact ties in every draw. Seeds are averaged within a split, then splits are averaged equally.
- One multiplicity family of **10** contrasts (5 from P1 + 5 from P2):
  - Bonferroni two-sided percentile intervals (0.25 / 99.75);
  - Holm-adjusted bootstrap p-values, where p = 2(1 + min tail)/(1 + valid draws).
- Ordinary 95 % intervals, valid and undefined draw counts, and leave-one-split-out deltas are also reported.
- The registered T4B result (T4 − CBDebug, 10,000 draws, family 2: Δ 0.1927, CI [0.1467, 0.2390]) is preserved separately and unchanged.
- No row selection by significance.
