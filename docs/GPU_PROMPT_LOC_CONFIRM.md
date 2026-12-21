# Machine prompt — A74 location test on HIBA and MSKCC

```
You are the GPU machine agent for hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5 (push only there, no new branch, no
PR, no force-push). Run ONE registered study: A74, docs/extensions/loc_confirm_20261222/PROTOCOL.md. Pull and read it in full first. It is
the registration of record; if anything below disagrees with it, the protocol wins. Do not start any other experiment.

LIMITS
- New spend for this study: at most US$3, idle time included. Report the hourly rate and current spend first. Stop before the limit and
  leave a resume command.
- Never stop, destroy or resize the machine; only I do that. Never overwrite or delete earlier results, markers or private files.
- Private, never committed: images, masks, renders, features, per-image predictions, weights, tokens. Commit code, tests, counts, hashes, aggregates.
- Do not accept licences for me. HIBA and MSKCC come from PanDerm's public archive link, as in A73 Step 3.

STEP 0 — INVENTORY (report before going on)
- Is this the earlier instance? List what exists: /workspace/data/final/step3/{HIBA,MSKCC}, the PanDerm-L weights,
  /workspace/data/shared/lesion_unet/unet_resnet34_384.pt, and the PAD location features (padloc_*, padx_*).
- If the instance is new: rebuild the environment and download the two datasets and the PanDerm-L weights. If the U-Net file is missing, retrain it with
  scripts/data/train_lesion_unet.py, record its sha256, and say in STATUS that it is a retrained copy.
- Give free disk, GPU, CPU quota and your own time and cost estimate. If the estimate exceeds US$3, stop and ask me.

STEP 1 — CODE AND TESTS (no real scores)
- New code only under scripts/replication/extensions/loc_confirm/, tests under tests/extensions/loc_confirm/.
- Reuse, do not rewrite: P27.render and P27's U-Net mask procedure; wtss.synthetic.find_best_placements_for_mask and presence_vector; the W
  extraction of final/pdfeat.py; the masked view of v8feats (first 2,048 columns = masked); ablate.Arm("A1"); stages.fit8 / select8
  for T0 and T4 (pass splits in the a8_raw_splits format, with no natural flags).
- Beware module names: several folders contain a common.py. Assert the file path of every imported project module.
- Write all tests in protocol §6. If the PAD features exist, run the parity check (interaction 0.40653; losses 0.41721 and 0.01068; each within 0.005).
  If parity fails, stop and report.

STEP 2 — LABEL-FREE PREPARATION
- Exclusions in the registered order, with counts at every step. Assert the ISIC overlap counts first (MSKCC 1,726 and 1,907; HIBA 0).
  The ISIC 2019 IDs are also in results/replication/isic2019_artifacts/isic2019_artifact_flags.csv.
- Then patient groups, folds, masks, placements, feasibility, the support rule, renders and the zero-tolerance render audit.
- Extract features for clean, disc inside and disc outside (whole image and masked view), and neutral inside / outside (masked view, marked test images only).
  All versions go through the same decode and downscale path. Do not reuse cached Step 3 features.
- Labels may be used here only for stratified folds, disc assignment and support counts.
- Append counts and hashes to docs/extensions/loc_confirm_20261222/STATUS.md and push.

STEP 3 — SELECT AND FREEZE
- Fit on training folds and choose on validation folds only. CPU, float64, 4 threads, CUDA hidden.
- Write choices.json (settings, grids, failed settings, fold / exclusion / feature hashes, code commit). Commit, push, and verify it on the remote.

STEP 4 — SCORE ONCE
- One start marker per dataset, written before evaluation. Score HIBA and MSKCC, both, whatever the first shows. No rerun, no change after seeing a score.
- An engineering crash before any score is written may be fixed and resumed; log it. If a score may have been seen, stop and ask me.
- Compute H1, the gatekept H2 and the descriptive rows exactly as in protocol §5.

STEP 5 — REPORT
- results/extensions/loc_confirm_20261222/: counts.csv, results.csv, per_fold.csv, choices.json, manifest.json.
- docs/extensions/loc_confirm_20261222/REPORT.md: first line = the registered overall wording. Then one table per dataset: images, melanomas, patients, marked images; AUROC outside /
  inside / clean for A1-in, A1-out and T4; both losses; interaction with 97.5 % interval; pass or fail. Then the checks, and any deviation.
- Say that clean images of both datasets had been scored before in A73 Step 3. Label H1 / H2 rows "pre-registered" and all others "*".
- Regenerate the tables from the saved private predictions and confirm they are identical.
- Push, then send me: the verdict for each dataset, the interaction values, anything that went wrong, spend, and which private files would be lost if I destroy the machine.
```
