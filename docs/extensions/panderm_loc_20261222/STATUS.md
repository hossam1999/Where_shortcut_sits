# Status (append-only, UTC)
- 2026-12-22 16:16 — Registered. No PanDerm probe has been fitted or scored on the A74 folds.
- 2026-12-22 16:24 — Code and 11 tests written (all pass); no probe fitted or scored on the A74 folds. Tests: test rows, order, labels and marks equal A74's T4 predictions; training rows and versions equal T4's own training sets; no test or validation row in a
  fit; P-3v holds each training image exactly three times; contrast signs and the verdict rule; T4's AUROCs and intervals recomputed from the saved predictions equal the A74 report; predictions go through PanDerm's own code.
  Details the protocol leaves open, fixed now: (1) seed 0 for `train_linear_probe`, the value `linear_eval.py` passes (the function's own default is 100), so the fits use the call the parity check covers; (2) parity runs `linear_eval.py` unmodified;
  (3) probabilities are PanDerm's `predict_proba` in float32; (4) the subset repeats every "outside" contrast and every contrast with P-3v, without the location losses.
  PanDerm's code needs pycm, mlxtend and art; they are in a separate folder (/workspace/envs/pdl_extra), so the environment used by A75 is unchanged.
  GPU use: A75's launcher is held only between two of its runs (after split 5, variant C, seed 0) and released right after; no A75 run is stopped, restarted or changed.
