# T4-9 decision pilot — feasibility log (2026-12-20 19:06:50 UTC)
Kit: README sha af47ff96…, pilot.py 411a1807…, test_pilot.py 3b8c1457… (copied unchanged). Python 3.12.16, numpy 2.5.4, scikit-learn 1.9.1 (kit tested on 1.8.0).
Unit tests (synthetic only): 6/6 pass.
Preconditions: T4B9 finished (eval + rebuild identical). Spend at start 23.422 USD.
Input inventory (validation partitions rs0-rs4):
- T4-9 validation probabilities: NOT stored; derivable by inference from sealed T4LS states (no refit). Not computed.
- R0 (PanDerm probe) validation probabilities: NOT stored. E1 saved test-fold scores only (results/v7l_p1/e1_scores.csv.gz) and no fitted weights.
- R7 (v7L) validation probabilities: NOT stored (same). chosen.csv holds one validation score per split, not per-image probabilities.
Producing R0/R7 validation arrays requires refitting both classifiers = classifier retraining, excluded by the authorization and README step 3.
Outcome per README step 3: feasibility report, STOP. No validation file built, pilot.py not run on data, no test path read.
2026-12-20 19:17:44 UTC — pilot verdict STOP (pilot_output.json sha 9b5aec11dd6cac18…). Per README: retain T4-9 unchanged, no further tuning, no candidate. No test path read.
