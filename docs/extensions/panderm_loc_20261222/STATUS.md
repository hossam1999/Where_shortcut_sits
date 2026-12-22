# Status (append-only, UTC)
- 2026-12-22 16:16 — Registered. No PanDerm probe has been fitted or scored on the A74 folds.
- 2026-12-22 16:24 — Code and 11 tests written (all pass); no probe fitted or scored on the A74 folds. Tests: test rows, order, labels and marks equal A74's T4 predictions; training rows and versions equal T4's own training sets; no test or validation row in a
  fit; P-3v holds each training image exactly three times; contrast signs and the verdict rule; T4's AUROCs and intervals recomputed from the saved predictions equal the A74 report; predictions go through PanDerm's own code.
  Details the protocol leaves open, fixed now: (1) seed 0 for `train_linear_probe`, the value `linear_eval.py` passes (the function's own default is 100), so the fits use the call the parity check covers; (2) parity runs `linear_eval.py` unmodified;
  (3) probabilities are PanDerm's `predict_proba` in float32; (4) the subset repeats every "outside" contrast and every contrast with P-3v, without the location losses.
  PanDerm's code needs pycm, mlxtend and art; they are in a separate folder (/workspace/envs/pdl_extra), so the environment used by A75 is unchanged.
  GPU use: A75's launcher is held only between two of its runs (after split 5, variant C, seed 0) and released right after; no A75 run is stopped, restarted or changed.
- 2026-12-22 17:03 — Parity passed (`linear_eval.py` unmodified): HIBA 0.94917 (earlier 0.94917), MSKCC 0.75840 (earlier 0.75835). One-view features extracted, every input equal to its audited hash. P-in, P-out, P-clean, P-3v fitted in all five folds of both datasets, training folds only.
  `choices.json` holds the hashes of the weights, features, code and A74 inputs. A75's launcher was held from the end of its second run (16:48) and released when the fits ended. No test score exists for any probe on the A74 folds.
- 2026-12-22 17:09 — Scored once per dataset (HIBA 17:04:04, MSKCC 17:04:20) after the freeze was verified on the remote. Statistics recomputed identically; REPORT.md written. Added cost about US$0.03 (15 min of machine time). A76 is complete.
