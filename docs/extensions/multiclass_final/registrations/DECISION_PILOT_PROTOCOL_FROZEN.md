# T4-9 decision pilot — frozen protocol (2026-12-20 19:12:28 UTC, before any pilot output)
Authorization: author, 2026-12-20 (narrow exception: validation-only refits of E1 R0 / R7). Validation only; no test arrays.
Procedure (fixed): README "One fixed decision rule" and "Proposed development screen" exactly as shipped; pilot.py unchanged
(sha256 411a1807e8670a63f792cee11c2aa4efc87484ce06ab257b552a2ea89e2846d3). Arms: t4 = T4-9 (T4LS sealed states, inference only),
r0 = E1 R0 PanDerm probe, r7 = E1 R7 v7L (refit with E1 code, train -> val only). lesion = lesion_id merged over exact-duplicate
(file sha256) components within each validation partition. Verdict = pilot.py verdict; no other variant, no change of thresholds.
Descriptive extras (code/analysis.py): per-class recall, fixed/broken, MEL / SCC recall, per-fold, exploratory lesion-group bootstrap
(10,000, seed 20261220, decisions fixed). T4-9b: existing validation metrics only (descriptive).
Known design notes recorded before outputs: (1) the "common shift" (1-r)F/2 is multiplied by class-specific 0.5*h_c, so it is a
class-size-dependent offset, larger for well-populated classes; (2) T4-9 and R7 hyperparameters were selected on these same validation
folds, R0 uses a fixed C: the screen's comparisons with raw R0 are favourably biased for T4-9 / R7.
Code sha256: refit_val.py 26ce15484c4c62b5…, t4_val.py 0c0e9d51b7b837ff…, build_inputs.py 962a88f3a64ca666…, analysis.py bbb0b5bad3dffadb…
Environment: Python 3.12.16, numpy 2.5.4, scikit-learn 1.9.1 (kit tested on 1.8.0).
