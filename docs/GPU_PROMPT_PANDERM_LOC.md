# Machine prompt — A76 PanDerm's classifier in the A74 disc test

```
SMALL ADDED TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): study A76. Pull and read docs/extensions/panderm_loc_20261222/PROTOCOL.md in
full first. It is the registration of record; if anything below disagrees, the protocol wins.

ORDER WITH A75
- A75 (CPT) keeps running and keeps priority. Do not stop, restart or change any A75 run, file or choice. Use the GPU for A76 only between two A75 training runs. CPU work
  may run beside A75 if it does not slow it by more than about 5 %.
- Do not change any A74 file, result or marker. Read A74's private data only.

LIMITS
- New spend for A76: at most US$0.50, counted as the extra time it adds. Same rules as before: push only to this branch, no force-push; never stop, destroy or resize the machine; private data
  stay private; commit only code, tests, counts, hashes and aggregates.

STEPS
1. Code under scripts/replication/extensions/panderm_loc/, tests under tests/extensions/panderm_loc/. Reuse A74's lc.py for folds, renders, assignment, bootstrap and hashes. Call PanDerm's own
   get_encoder and train_linear_probe from the pinned copy; do not rewrite them. The cached W features are 8-view means and are NOT the paper's one-view feature: do not use them.
2. Tests: same rows, order and labels as A74's T4 predictions; training rows equal T4's; no test row reaches a fit; the P-3v set has exactly three copies per training image; signs of the
   contrasts; T4's AUROCs recomputed from the saved predictions equal the A74 report.
3. Parity check on the released splits (HIBA 0.9492, MSKCC 0.7583, within 0.005). If it fails, stop and report.
4. Extract one-view features for clean, disc inside and disc outside from A74's audited arrays, checking each input against its recorded hash.
5. Fit P-in, P-out, P-clean and P-3v per fold. Push choices.json (weight hashes, input hashes, code commit) and verify it on the remote before any test score.
6. Score HIBA and MSKCC once each, both, whatever the first shows. Then compute the registered contrasts, including the visible-disc subset.
7. Report: results/extensions/panderm_loc_20261222/ (results.csv, per_fold.csv, choices.json) and docs/extensions/panderm_loc_20261222/REPORT.md. Start with the primary result for each dataset,
   then directly T4 against P-clean on clean images and T4 against P-3v, then the tables, the required statements from section 5, and any deviation. Mark every row "*".
   Rebuild the tables from the saved predictions, confirm they are identical, and push.
8. Send me: P-in, P-out, P-clean, P-3v and T4 at clean / outside / inside for both datasets, the primary contrasts with intervals, T4 minus P-3v, anything that went wrong, and the added cost.
```
