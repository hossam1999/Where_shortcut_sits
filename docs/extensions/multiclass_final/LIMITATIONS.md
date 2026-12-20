# Limitations

1. **Reused test data.** All BCN20000 test folds had been scored before (P26, E1, round 7). T4LS, T4B9 and the pilot are
   exploratory; T4B9 was designed after T4LS test results were seen. No multiclass result is an independent confirmation.
2. **Adaptive selection.** The T4-9 representation, LEACE settings and grid were developed over many earlier rounds on
   overlapping BCN data; validation folds used for the pilot were also used to select T4-9's and v7L's hyperparameters.
3. **Released split leakage.** 90.4 % of released test images show lesions present in training; released-split gains mix
   lesion memorisation with generalisation.
4. **Near-duplicates.** Different-lesion near-duplicates involving test images exist (exact 10 pairs over all splits, pHash ≤ 2
   93, cosine ≥ 0.99 23); reported only, no exclusion sensitivity was run for T4LS or T4B9.
5. **Multiplicity.** Only T4B and T4LS registered adjusted intervals; T4B9 registered single 95 % primaries per evaluation.
   Many contrasts are reported; secondary p-values are descriptive.
6. **Non-independent splits.** Five re-splits share images across partitions of different re-splits; the crossed bootstrap
   treats re-splits as exchangeable draws, which can understate uncertainty.
7. **Trade-offs.** T4-9b's balanced-accuracy gain costs majority-class recall on lesion-disjoint splits
   (basal cell carcinoma 0.804 → 0.662, nevus 0.794 → 0.722, melanoma 0.699 → 0.675 vs T4-9).
8. **Shortcut robustness is not shown for nine classes.** The disc-reversal robustness evidence is binary (BCN, PAD, ISIC); no
   nine-class reversal test was run. Clean nine-class metrics cannot support a robustness claim.
9. **Different supervision vs CBDebug.** T4 uses natural-artifact labels and lesion masks for training views; CBDebug uses concept
   feedback; encoders differ. The CBDebug reproduction is qualified (0.498 vs 0.580 reported).
10. **Small rare classes.** Solar lentigo, dermatofibroma and vascular lesions have about 11–21 images per test fold; per-class
    estimates are noisy; released-split per-class values rest on very few images.
11. **Engineering corrections** (logged, before results were seen): T4LS save-type crash and rescore under the same seal; T4B9
    development restart for thread contention.
12. **MILK10k** has no patient identifiers in the public metadata; grouping is by lesion; possible encoder pretraining exposure
    to ISIC images cannot be excluded.
