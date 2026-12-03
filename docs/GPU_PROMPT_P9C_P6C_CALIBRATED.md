# Prompt: P9c + P6c — calibrated paper-version re-implementations of SilverLining and PLDG (A69)

New machine: 24 GB GPU (RTX 3090 / 4090 / A5000 class), ≥ 150 GB disk. Paste everything inside the code block.

```
You are the P9c/P6c machine of my MSc thesis replication programme. Earlier items are finished; do not touch them. You run
unattended: never wait for me; record every decision in STATUS and continue; collect questions for the final report.

1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5.
   Read docs/PREREGISTRATION_REPLICATION.md sections 1-2, A38, A44-A47, A49-A59, A64, A68 and A69 (A69 is your contract); the P6b
   and P9 sections of docs/REPLICATION_RESULTS.md; results/replication/pldg/ and results/replication/silverlining/ (gap
   investigation, diagnostics, port reviews); third_party/pldg/ and third_party/silverlining/ SOURCE.md files.
2. SILVERLINING FIRST. Register "A63-P9c" at the end of the pre-registration: the paper's method as written (equations, stated
   settings), every detail the paper leaves open with the code's value, the paper-code items treated as paper (A52 cleaning etc.),
   the calibration knobs (only unstated details + listed paper-code items) with their ranges, the calibration-set construction (no
   test image), unit tests, toy check, seeds 10-12, test sets, the comparison with the COMMITTED arm scores (never re-run). Push
   BEFORE any build, calibration run or score.
3. Implement in scripts/replication/p9c_silverlining/ (README mapping every equation / setting to page / equation / table); tests;
   toy check. Calibrate (<= 20 configurations, each logged in results/replication/silverlining_p9c/calibration_log.csv); freeze the
   closest per setting; record in STATUS before any test score. Final seeds, each scored once; gate distance; comparison per A69 with
   the committed arm scores; section P9c in docs/REPLICATION_RESULTS.md. Push. Budget US$10.
4. THEN PLDG (only if step 3 is pushed): register "A63-P6c" the same way (paper version incl. the A55 items as the paper states them;
   calibration set built like test_bias_1_1 from Bissoto split-2 data not in split 1's test, checked by image id; <= 6
   configurations); push before anything; implement in scripts/replication/p6c_pldg/; calibrate; freeze; seeds 0-4 scored once on
   test_bias_1_1 (+ test_bias_0_1 clean check); comparison per A69 with the committed P6b arm scores; section P6c. Budget US$15.
Rules: our arms are never re-run or re-tuned; the test sets are never used before a configuration is frozen; no change beyond A69
and the registrations; engineering-only speed-ups; before every push git pull --no-edit origin claude/festive-bohr-95evo5; push to
that branch only; never commit images, data, features, checkpoints, weights or credentials; never contact authors or accept
licences for me. Heartbeat in STATUS every 2 h ("P9c/P6c machine"). End: one report (registrations, calibration summaries,
frozen settings, gates, comparisons, spend, open questions) and "P9c/P6c MACHINE DONE - safe to destroy", then stop.
```
