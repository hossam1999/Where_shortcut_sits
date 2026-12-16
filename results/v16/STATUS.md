# v16 status

- 2026-12-16 16:37 UTC — registered (docs/PREREGISTRATION_V16.md, A72 am. 13). Prototype tests 9/9 pass. Pre-registration data checks
  done (§1). No v16 fit yet.
- 2026-12-16 16:38 UTC — pilot (E7 PAD training rows only; 3 patient-grouped folds, seed 16; feasibility, not a gate):
  - Per fold: 107–114 repeated lesions, 63–68 informative patients and 102–105 pairs.
  - V16: 1,173 / 1,493 correct (78.57 %), macro-F1 0.735, log loss 0.605.
  - G+L: 1,169 / 1,493 (78.30 %), macro-F1 0.727, log loss 0.603.
  - 9 fixed, 5 broken. Fold accuracies: V16 vs G+L, see pilot.json.
  - Hyperparameters unchanged.
