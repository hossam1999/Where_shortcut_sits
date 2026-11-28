# Prompt: reproduce PLDG and compare (P6b, amendment A44)

Paste everything inside the code block into Claude Code on a GPU machine. It needs at least 16 GB of GPU memory (P6 used
activation checkpointing on 16 GB), about 40 GB of disk, and roughly 10–15 GPU-hours.

```
You are running P6b of my MSc thesis replication programme: reproduce PLDG (Yan et al., IEEE TMI 2025, arXiv 2401.03002)
on Bissoto's ISIC 2019 trap sets and compare it with our method under the rules registered in amendment A44.

READ FIRST (in this order)
1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5
2. docs/PREREGISTRATION_REPLICATION.md: section 1-2 (rules, bootstrap), A33-A39, A41, A42 (P6 = EPVT, which this mirrors), A44 (this task).
   third_party/epvt/SOURCE.md (both papers, data rebuild, port, activation checkpointing, PLDG skin path).
   docs/REPLICATION_RESULTS.md section P6 (what EPVT's run looked like).
   A44 is the contract. If anything in it cannot be done as written, stop and tell me; do not improvise.

SETUP
3. Our environment: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .
   export WTSS_DATA=<data folder> (WTSS_CACHE defaults to $WTSS_DATA/cache)
4. PLDG environment, separate, as P6's (third_party/epvt/SOURCE.md "Upstream environment": timm 0.4.12 as theirs; torch built
   for this GPU). Clone github.com/SiyuanYan1/PLDG at 1dd999924e72e98b277fcbbd145e69db07993e13. Also clone EPVT at
   8d46593a091ad41c92508e1569a108953cacfb31 and apply third_party/epvt/*.patch (needed for the shared data grouping).
5. Record GPU model, driver, CUDA, torch and timm versions in REPLICATION_STATUS.md.

DATA (public; I will give you any credentials directly. Never commit or print them.)
6. ISIC 2019 training images, ground truth and metadata (scripts/data/download_data.sh; licence CC BY-NC; 25,331 images;
   check the listing hash in docs/DATA_MANIFEST.md). Bissoto trap sets and artifact annotations:
   github.com/alceubissoto/artifact-generalization-skin @ 54b20fbcd53524616f64bb5b9237eebc2cb270b8.
   For arm a's lesion ROIs: ISIC 2018 Task 1 masks and HAM10000 segmentations (download_data.sh). Verify every count against
   DATA_MANIFEST.md and report differences before going on.
7. Rebuild the grouped trap-set folders with scripts/replication/p6_epvt_group.py (unchanged) for bias 1 and 0.9, split 1.
   Counts must equal third_party/epvt/SOURCE.md (bias 1 split 1: train 12,359, val 2,059, test 6,181). Map the domain-folder
   names to the full names PLDG's DG_Dataset reads (clean/dark_corner/gel_bubble/hair/ruler) by symlinks, not copies.

PORT (write third_party/pldg/SOURCE.md and third_party/pldg/*.patch; commit them)
8. Port only what A44 allows: paths to environment variables and the trap-set split (as P6's paths_port.patch), folder
   names, and activation checkpointing if memory requires it. If you use checkpointing, repeat P6's check
   (scripts/replication/p6_ckpt_check.py approach): identical loss and gradients on 8 real training images; report it.
   The training set must use EPVT's training transform (A44: the paper's augmentation wins over the released split='val').
9. STOP AND REPORT before any training run:
   - how the released PLDG code defines an epoch, and how many steps "100 epochs" is in that unit for bias 1 and 0.9;
   - the patience counter's unit;
   - the prompt length, clustering epochs and number of pseudo-domains you will use, with file and line references;
   - a CPU or 2-step GPU smoke test showing the trainer runs end to end on the trap-set split.
   Wait for my confirmation. This is the A44 epoch-unit check.

RUNS (after my confirmation)
10. Bias 1, seed 0 first; time it. If 10 runs (2 bias levels x seeds 0-4) would exceed about 15 GPU-hours, ask me first.
    Then bias 1 seeds 1-4, then bias 0.9 seeds 0-4. Each run: best-validation checkpoint on val_bias_<b>_1 ROC-AUC, scored
    once on test_bias_<b>_1 and once on test_bias_0_1 (the A42-style clean check, reported only). Save per-image test scores
    as csv.gz under results/replication/pldg/runs/<run>/ (same format as results/replication/epvt/runs/).
    Copy each checkpoint off the machine if I give you a storage target; never commit checkpoints.
11. Gate (A44): 5-seed mean vs target 0.714 (bias 1) and 0.786 (bias 0.9); pass if within 0.05. Also report the gap against
    0.03. Write results/replication/pldg/gate.json and report it to me before the comparison.

ARM A AND COMPARISON
12. Lesion ROIs as A39. If no committed ROIs exist for these images, rebuild them with the unchanged lesion U-Net script
    (scripts/data/train_lesion_unet.py); the ROI source table must match results/replication/epvt/arms/roi_sources.csv.
    Report the U-Net's held-out Dice (P6: 0.942).
13. Arm a: mask_cmc on the 768-d input of PLDG's classifier (prompted pass) for lesion-masked images through their eval
    transform; one head per PLDG seed; C in {0.01, 0.1, 1, 10} by validation AUROC; artifact flags as A41.
    Arms b, c, d: do NOT re-run. Reuse results/replication/epvt/arms/scores_test_bias1*.csv.gz unchanged.
14. Comparison exactly as A44 / A39: crossed seed x image bootstrap (wtss.replication_stats.paired_bootstrap, 10,000
    replicates), Holm over 8, Holm-adjusted 95% CIs (as scripts/replication/p6_holm_ci.py). Write
    results/replication/pldg/comparison.{csv,md} and clean_check.{csv,md}. A bias level that failed the gate is reported as
    second-tier (descriptive).

REPORTING AND RULES
15. Update docs/REPLICATION_RESULTS.md (new section P6b) and docs/REPLICATION_STATUS.md as results arrive; heartbeat every
    2 h in STATUS. Any deviation from A44 is a dated amendment (A45, ...) written BEFORE the affected result, never after.
16. Each test set is scored once. Settings are chosen on validation data only. Report results whichever way they go.
17. Commit often; push to claude/festive-bohr-95evo5 only; no new branches, no pull requests. Never commit data, images,
    checkpoints, features or credentials. Small per-image score files (csv.gz) are allowed.
18. FIRST REPORT TO ME: hardware, data counts, the step-9 epoch-unit report and the smoke test. Then wait.
```
