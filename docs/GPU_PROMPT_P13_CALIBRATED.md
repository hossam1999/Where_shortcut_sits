# Prompt: P13 — calibrated re-implementation of a 2024-2026 ISIC method (A68)

New machine: ≥ 16 GB GPU, ≥ 100 GB disk. Paste everything inside the code block.

```
You are the P13 machine of my MSc thesis replication programme. Earlier items are finished; do not touch them. You run
unattended: never wait for me; record every decision in STATUS and continue; collect questions for the final report.

1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5.
   Read docs/PREREGISTRATION_REPLICATION.md sections 1-2, A20, A21, A38, A39, A45, A51, A59, A63, A64, A66 and A68 (A68 is your
   contract); docs/CANDIDATE_SCREEN.md (all P12 screens); docs/REPLICATION_RESULTS.md P6, P7, P11; scripts/replication/.
2. Choose the target (<= 2 h) under A68: first APDG (MICCAI 2026, dermoscopy): open the paper and supplement, identify its data
   and whether its test set can be built; if usable, it is the target. Otherwise the next eligible 2024-2026 strong-venue ISIC
   method from the screens or a short new search. Append the choice and reasons to docs/CANDIDATE_SCREEN.md ("2026-12-03, P13").
3. Register "A63-P13" (A68 list) and push BEFORE any download, build, run or score.
4. Implement in scripts/replication/p13_<name>/ with a README mapping every equation / setting to page / equation / table; unit
   tests in tests/; a toy check. Build train' / calibration set / test exactly as registered.
5. Calibration (A68): match the published baseline row first, then the method; only unstated details; at most 20 configurations,
   each logged with its calibration score in results/replication/<name>/calibration_log.csv; never touch the real test set. Freeze
   the closest configuration and record it in STATUS before any test score.
6. Final: the frozen method (seeds as registered) and arms a-d, ERM and "ROI masking alone" (A39 lesion ROI), each scored once on the
   real test set; gate distance; comparison per A68; results/replication/<name>/{gate,comparison,arms}.{json,csv,md}; section P13
   in docs/REPLICATION_RESULTS.md with the wording "calibrated re-implementation".
Rules: no change beyond A68 / the registration; our arms never tuned on calibration or test data; engineering-only speed-ups;
before every push git pull --no-edit origin claude/festive-bohr-95evo5; push to that branch only; never commit images, data,
features, checkpoints, weights or credentials; never contact authors or accept licences for me. Budget US$15; heartbeat in STATUS
every 2 h ("P13 machine"). End: one report (target and why, registration commit, calibration log summary, frozen settings, gate,
comparison, open questions, spend) and "P13 MACHINE DONE - safe to destroy", then stop.
```
