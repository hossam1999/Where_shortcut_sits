# Machine prompt — v7L method paper, phase P1 (A71)

Paste everything in the code block into the machine's Claude session. Requirements: one NVIDIA GPU with ≥ 24 GB, ≥ 32 GB RAM,
≥ 120 GB disk, a PyTorch / CUDA 12.x image. Cap US$6.

```
You are the P1 machine for the thesis repository hossam1999/Where_shortcut_sits. Work only on branch claude/festive-bohr-95evo5.

READ FIRST (git clone, then git checkout claude/festive-bohr-95evo5; git pull --no-edit):
- docs/PREREGISTRATION_V7L_P1.md  (the registration: arms R0-R7, experiments E0-E4, endpoints, statistics, decision rules)
- docs/PREREGISTRATION_REPLICATION.md, amendment A71 (last entry)
- scripts/replication/p26_panderm/README.md, lesion_split.py, location.py  (PanDerm setup, splits, disc placement)
- scripts/replication/arm_v3/armv3.py, armv4.py, armv7.py, armv7l.py  (v7 and v7L; frozen - do not edit)
- scripts/replication/p16_cbdebug/README.md and location.py  (CBDebug trap sets for E3)
The registration is binding. If anything in it cannot be done as written, STOP and report; do not improvise.

SETUP
1. Environment as in the P26 README: PanDerm code github.com/SiyuanYan1/PanDerm @ fd7a807 under /workspace/third_party/PanDerm,
   released weights panderm_ll_data6_checkpoint-499.pth; record the SHA-256 of the weights in results/v7l_p1/STATUS.md.
2. Data under /workspace/data (never inside the repo): BCN20000 images + their bcn20000.csv as in P26; the lesion masks
   (rebuild masks224 with the shared U-Net exactly as P26 did if not present); the ISIC 2018 trap-set images for E3 as in P16.
3. Nothing from /workspace/data, no images, features, weights or credentials is ever committed. Commit only code, tests,
   small csv/json/md results and per-image score files (*.csv.gz).

ORDER (push after each step; git pull --no-edit before every push; retry pushes with backoff; never force-push)
E0  Write scripts/replication/v7l_p1/ (README mapping every step to the registration; runner; global-LEACE eraser = armv4.leace
    without the per-class centring, same shrinkage 0.1; lesion-level bootstrap) + tests/test_v7l_p1.py (global vs within-class
    LEACE on a toy where they must differ; bootstrap keeps all images of a lesion together; fold ids never overlap by lesion).
    Run the tests. Then the E0 checks of the registration (manifest, lesion overlaps: 0 for re-splits and 1,123 test images on
    the released split, class and flag counts per fold, flags passing the >=3 rule, feature hashes, evaluator table reproducing
    P26's probe numbers). Any failure: STOP, push the report, tell me.
E1  Features once (PanDerm-Large: their LP feature; v7 two-view features with D4) for all BCN20000 images; arms R0-R7 on the
    five lesion-disjoint re-splits with natural validation; each test fold scored once per arm; R0, R5, R7 also on the released
    split (reported, no verdict). Families N1 / N2 as registered.
E2  Location test on the same folds: disc placements, presence (train 90/10, validation = training environment, test reversed,
    plus clean); arms R0, R2, R4, R5 and R7 under disc-only and disc+3 flags; the 50 % validation sensitivity beside.
    Families L1 / L2 as registered.
E3  CBDebug matched comparison exactly as registered (descriptive).
E4  Natural vignetting strata from the E1 predictions (descriptive).

OUTPUT
results/v7l_p1/: STATUS.md (running log with spend), e0_checks.json/md, e1_{scores.csv.gz,comparison.csv,summary.md},
e2_{...}, e3_{...}, e4_{...}, flags_used.csv (arm x split x flag), chosen.csv (arm x split: C, eraser mode). Then
docs/V7L_P1_RESULTS.md: one table per experiment, the four primary contrasts with 97.5 % intervals, and the row of the
registration's decision table that the results select (quote the rule; do not add a new one).

RULES
- No change to arms, grid, flags, splits, endpoints or validation after a test score exists; a deviation is a dated note in
  STATUS.md stating whether any P1 score had been seen, and a matching amendment line appended to A71 - never an edit.
- Engineering-only speed-ups (batching, caching, mixed precision for feature extraction only if the P26 run used it).
- Budget US$6: log spend in STATUS.md every 2 h; at US$6 stop, push, report.
- Never contact anyone, never accept a licence for the author, never paste a token in a file or a message.
- End: one report (E0 checks, the four primary contrasts with intervals, secondary highlights, the decision-table row, spend,
  open questions), then write "P1 MACHINE DONE - safe to destroy" in results/v7l_p1/STATUS.md and stop.
```
