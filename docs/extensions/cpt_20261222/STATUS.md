# Status (append-only, UTC)
- 2026-12-22 13:42 — Registered. No code, training or score of ours exists.
- 2026-12-22 15:57 — Started after A74's REPORT.md was pushed (6da29b2). The authors' repositories were not opened or downloaded.
  - **Author's decision:** no saved T4B predictions exist. T4 is refitted as in section 4, and its acceptance check is done and recorded before any CPT test score. If it fails: "unavailable", point estimates only.
  - **Inputs:** ViT-B/16 ImageNet-21k, 412,815,506 bytes, md5 as registered, sha256 ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d. Trap sets at f93c865. Per split 1,822 / 154 / 618; training groups 412 / 1,045 / 217 / 148
    in all five; test IDs and labels equal `cbdebug_scores.csv.gz`. 2,594 images cached (shorter side at most 512 px, LANCZOS), sha256 over all 40ce0b8f584bc0dd9359ffec4a5e0b262517aa37977e129a03d721a46606f5c4.
    The machine's own copies of the ISIC 2018 Task 1/2 images are used. The training code reads only the training and validation tables; the test tables are stored apart and opened by the scoring script only.
  - **Tests:** 27 pass (weight steps 13, data 6, model and training 8). They include: 47,618 trainable parameters and nothing else changes in a step; the forward pass equals an independent ViT with prompts inserted and
    replaced; group gradients equal separate backward passes; both weight steps equal hand-worked cases and an independent vertex solver; sampler shares; splits; the test set out of reach; resuming gives the same run.
  - **Details the protocol leaves open, fixed now:** (1) single precision with TF32 matrix products and deterministic kernels; group gradients within about 0.1 % of double precision. (2) The last, smaller batch of an epoch is used (114 steps).
    (3) Augmentation order as listed; bilinear resampling. (4) The matrix of inner products is divided by its largest diagonal entry before the programme is solved, which changes no constraint; the 1e-4 thresholds use unscaled values.
    (5) Variant P, 1/K when a group is missing means 1 / (groups present), since the missing one has w = 0. (6) Equal biases start at 0 (their common value does not affect the softmax). (7) Validation AUROC uses the logit difference.
  - **Found while testing:** with unequal losses variant C's programme always has a solution (the minimum-norm combination of the group gradients meets every bound); "no solution" can occur only for near-equal losses.
  - **Timing (100 real-size steps, random images):** 0.107 s per step, 0.60 s per validation pass, about 0.41 h per run, 1.8 GB. Two runs at once gain 4 %, so runs go one after another. **Forecast:** 18 runs 7.3 h; with T4,
    scoring and report about 8.5 h, about US$1.10. Limit US$3. A75's spend counts from 15:45 UTC (machine total then US$1.97).
  - **Resume:** `python scripts/replication/extensions/cpt/cp_train.py run <split> <variant> <seed>` continues at the last finished epoch.
- 2026-12-22 16:02 — Step 4 prepared while split 5 trains (no T4 fit or score yet). P16's code with the U-Net of A74; the 15 split tables equal the T4B inputs by sha256. Images from the machine's own ISIC 2018 files through P16's geometry
  (tested equal to P16's download code). Lesion masks: 3 empty. Disc feasible at both positions for 2,479 of 2,594 images; split 1 keeps 1,770 training images as in T4B, test-feasible 563 (T4B 565). 3 more tests pass.
  sha256: images224 3d52c190c70c0669ae6d82656adda966b0dee0058bb489321c1f899f314438c3, masks224 dd9dec21a894d6bfa8c06982d2bb922af01b64f8a6a05c40ba373a9a8dd8516d, disc_images 7d4d0e428a01206ef0b8fa2723d11a2605e5a1fb80f0bb3b27acd8fa3c01c7c2.
- 2026-12-22 18:42 — **Step 2 done: split 5 trained, variant P chosen** (validation data only; no test image has been scored).
  - Best validation AUROC, seeds 0, 1, 2. P: 0.6902 (epoch 1), 0.6525 (epoch 5), 0.6383 (epoch 75); mean 0.6603. C: 0.6681 (epoch 1), 0.7154 (epoch 12), 0.5774 (epoch 80); mean 0.6536. Difference P − C +0.0067. Registered rule: higher mean, below 0.001 goes to P. **"CPT" is variant P from here on**; only it is trained on splits 1-4.
  - The difference is small beside the spread between seeds (154 validation images), so it is a rule-based choice, not evidence that one variant is better.
  - Weight-step events per seed. P: {"lp": 11398, "no_solution": 2}; {"lp": 11398, "no_solution": 2}; {"lp": 11398, "no_solution": 2}. C: {"lp": 9931, "missing": 1469}; {"lp": 9967, "missing": 1431, "balanced": 2}; {"lp": 10016, "missing": 1381, "balanced": 3}. No run diverged. Runtime 24.3-24.8 min per run.
- 2026-12-22 18:46 — Scoring and analysis code written before any CPT test score (`cp_score.py`, 12 more tests on synthetic data). The bootstrap uses T4B's own weights function and equals T4B's `cbd_eval` on synthetic data to 1e-12.
  The scoring path was run once on *validation* images in place of the test tables: it returned the recorded validation AUROC of two checkpoints exactly. The hue-jitter version uses one fixed factor per test image, the same for every run.
  Splits 1-4 are queued: variant P, seeds 0-2, same settings, starting when the T4 features have left the GPU.
- 2026-12-22 18:58 — **Step 4: T4 refit accepted** (one run, frozen settings, nothing tuned; before any CPT test score). AUROC of splits 1-5: 0.6846, 0.6886, 0.6739, 0.7082, 0.6875; mean 0.6885.
  Committed: 0.6840, 0.6916, 0.6765, 0.7082, 0.6912; mean 0.6903. Largest split difference 0.0036 (limit 0.02), mean difference 0.0017 (limit 0.01). The paired comparison is therefore available and uses the refit.
  The PanDerm features of the clean images are not byte-identical to T4B's (other machine); predictions sha256 224dcbc74fd1738ae3cd825b5f6cbda1c69870721883a9833db1962bbebc5429.
  Study A77 runs beside this one from now on (author's approval). It may hold the start of a CPT run between two runs; no run is stopped or changed.
- 2026-12-23 01:50 — **Steps 3 and 5: training finished, choices frozen, nothing scored.** Variant P on splits 1-4, seeds 0-2: 12 runs, 100 epochs each, none diverged, about 26 min per run.
  Best validation AUROC (seeds 0/1/2): split 1 0.6814, 0.7180, 0.7523; split 2 0.6317, 0.7347, 0.6796; split 3 0.6690, 0.6890, 0.5801; split 4 0.5871, 0.6133, 0.6076.
  All 36 checkpoints were reloaded and reproduce their recorded validation AUROC. `choices.json` is written; scoring starts only after the remote copy is verified.
- 2026-12-23 01:57 — **Scored once, reported.** Remote `choices.json` verified (a1ac79d); marker 2026-12-23 01:50:43 UTC; 33,372 private prediction rows, sha256 a3cdb4e63b23b3d598f8eedf422a63584c8426f5ca2bb1c12b05bc80168a63e8.
  Gate passed (0.641 against 0.649). T4 - CPT over five splits 0.066 [0.034, 0.097]: "T4 exceeded our reproduction of CPT on identical images". Statistics and tables rebuilt from the saved predictions are identical. Study complete; no further A75 run.
