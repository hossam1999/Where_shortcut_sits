# Machine prompt — A78 T4 on CPT's and EPVT's own encoders

```
NEW TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): study A78, T4's training method on the competitors' own encoders.
Pull and read docs/extensions/same_encoder_20261222/PROTOCOL.md in full first. It is the registration of record; if anything below disagrees, the protocol wins.

ORDER AND PARALLEL WORK
- Priority: A75 (CPT) first, A77 second, A78 third. I approve running A78 beside them when the CPU, GPU and memory limits allow. Never stop, restart or change a run, file, choice or marker of A75 or A77.
- Write code and tests now. Extract features between two CPT runs or when the GPU is free (ViT-B is small). Start fits when they do not slow A75 or A77.
- Do not recompute anything we have: no CPT, EPVT or PanDerm-L T4 run. Use A75's and A77's private predictions and the committed EPVT scores.

LIMITS
- New spend for A78: at most US$1, counting only time the machine would not otherwise be running. If the forecast is higher, stop and ask me.
- Push only to this branch, no force-push; never stop, destroy or resize the machine; no licence acceptance or login for me; images, weights, features and per-image predictions stay private.

STEP 1 — CODE AND TESTS
- New code only under scripts/replication/extensions/same_encoder/, tests under tests/extensions/same_encoder/. Reuse A75's ViT loader and image files, A77's loaders and renders, stages.fit8 and both analysis codes.
- Tests: encoder file hashes; the class token equals the encoder's own output (A75's loader for B21k, torchvision's forward for B1k); blocks 8, 9 and 11 are the ones captured; the 8 views are averaged and no view overwrites another;
  same originals, order and labels as T4 with PanDerm-L; test rows cannot reach a fit; the EPVT comparison returns the committed 0.6963 from the saved scores.
- Forecast time and cost from a few real-size fits on random data and on one training split. Real features needed more solver iterations than random ones in A77; allow for that.

STEP 2 — FEATURES, SELECTION, FREEZE
- ISIC 2018: B21k, five splits. ISIC 2019: B1k, bias 1, split 1. Arms T4, T3, N0. Push feature hashes, then choices.json, and verify it on the remote.

STEP 3 — SCORE ONCE, REPORT
- Score each benchmark once behind a start marker. E1 after A75 has scored CPT.
- results/extensions/same_encoder_20261222/: results.csv, per_split.csv, choices.json, manifest.json. docs/extensions/same_encoder_20261222/REPORT.md: first E1 and E2 in the registered wording, then the tables, the statements of
  section 6, and any deviation. Mark every row "*". Rebuild the tables from the saved predictions and confirm they are identical. Push.
- Send me: E1 and E2 with intervals, how much T4 loses when PanDerm-L is replaced, whether erasure still helps on each encoder, spend, and which private files would be lost if I destroy the machine.
```
