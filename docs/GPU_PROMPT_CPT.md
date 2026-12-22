# Machine prompt — A75 CPT on the ISIC trap sets

```
NEW TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): study A75, CPT (ICML 2024) re-implemented on the ISIC trap sets and
compared with T4. Pull and read docs/extensions/cpt_20261222/PROTOCOL.md in full first. It is the registration of record; if anything below disagrees, the protocol wins.

ORDER
- Finish A74 first. Do not start A75 until A74's REPORT.md is pushed. Do not change any A74 file, choice, marker or result.

LIMITS
- New spend for A75: at most US$3, idle time, storage and bandwidth included, separate from A74's limit. Leave a resume command if you stop.
- Same rules as A74: push only to this branch, no force-push; never stop, destroy or resize the machine; no licence acceptance or login for me; images, weights,
  checkpoints and per-image predictions stay private; commit only code, tests, counts, hashes and aggregates.
- Do NOT download, open or copy the authors' code (github.com/VietHoang1512/CPT or /CGR): it has no licence. Everything needed is in the protocol. If something is unclear, ask me.

STEP 1 — CODE AND TESTS (no real training)
- New code only under scripts/replication/extensions/cpt/, tests under tests/extensions/cpt/. Write your own prompted ViT, weight step, training loop, scoring and report.
- Get the ViT-B/16 ImageNet-21k weights from https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz and check size and md5. Check the loaded backbone: frozen, 224 px, patch 16.
- Tests on synthetic data: 47,618 trainable parameters and nothing else changes in a step; prompts are inserted and replaced as described; both weight-step variants against
  hand-worked small cases, including a missing group and a programme with no solution; w is on the simplex; equal losses; the sampler's group shares; the split equals the CBDebug
  test images and labels; the test set cannot be reached from the training code; resuming gives the same run.
- Time 100 real-size steps on random images. Report the time per run, how many runs fit side by side, and the total cost of 18 runs (split 5: 2 variants x 3 seeds; splits 1-4: 1 variant x 3
  seeds). If the total exceeds US$3, stop and ask me. Otherwise push and continue.

STEP 2 — SPLIT 5
- Train variants P and C with seeds 0, 1, 2. Log validation AUROC only. Choose the variant by mean validation AUROC as registered, and write the choice to STATUS and push it.

STEP 3 — SPLITS 1-4
- Train the chosen variant with seeds 0, 1, 2, same settings.

STEP 4 — T4
- If I supply the saved T4B predictions, check them as registered and use them.
- Otherwise refit T4 with its frozen settings through the existing code (P16 location pipeline, stages.fit8, t4_kit), with the retrained U-Net from A74. Apply the registered
  acceptance limits. Change nothing to reach them.

STEP 5 — FREEZE, THEN SCORE ONCE
- Push choices.json: chosen variant, every run's settings, best step, validation AUROC, checkpoint and input hashes, code commit. Verify it on the remote.
- Then score all test sets once, behind a start marker, and save the private predictions. No training or change after a test score is seen.

STEP 6 — REPORT
- results/extensions/cpt_20261222/: results.csv, per_split_seed.csv, choices.json, manifest.json. docs/extensions/cpt_20261222/REPORT.md: first the gate on split 5, then the registered
  wording for the comparison, then the tables, the required statement on what each method uses, and any deviation. Mark every row "*".
- Rebuild the tables from the saved predictions and confirm they are identical. Push.
- Send me: our CPT on split 5 against 0.649, the five-split difference with its 95 % interval, both variants, anything that went wrong, spend, and which private files would be lost if I
  destroy the machine.
```
