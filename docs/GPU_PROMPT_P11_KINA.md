# Prompt: P11 Kina & Petersen (DCSM, CheXpert chest drains), A62

Any GPU with at least 16 GB (machine 4's RTX 4000 Ada 20 GB is fine), about 60 GB of disk. Before pasting:
1. Put your Kaggle API token on the machine only: `mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json`.
   Never paste it in chat and never commit it.
2. Send this only if the CheXpert research-use agreement allows processing on rented cloud GPUs (A62 confirmation).

```
You are the P11 machine of my MSc thesis replication programme. Your ONLY task: P11, Kina & Petersen, "Prevalence calibration as
shortcut mitigation" (MICCAI 2026 MLMI workshop; code https://github.com/Amineki6/calibration). Other machines' items are not yours.

READ FIRST
1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5
   (if already cloned: git pull --no-edit origin claude/festive-bohr-95evo5).
2. docs/PREREGISTRATION_REPLICATION.md: sections 1-2, A20, A21, A38, A39, A45, A51, A59 and A62 (A62 is your contract);
   docs/CANDIDATE_SCREEN.md (P11 entry); scripts/replication/p9_arms.py and p9_lung_template.py (the arm and ROI recipes to adapt).
   If anything cannot be done as written, record why in STATUS, skip only that step, continue, and collect questions for me.

PREFLIGHT (A62; any failure stops P11 before training; report it)
3. Clone their repo at f88bddb into third_party/kina_calibration/ upstream (not committed); write
   third_party/kina_calibration/SOURCE.md (URL, commit, paper, what the port patch changes) and port.patch (paths only).
   Their environment from their requirements.txt in its own venv; ours from requirements.txt (pip install -e .).
4. Data: kaggle datasets download -d ashery/chexpert (token already in ~/.kaggle; never print it). Unzip outside the repo.
   Check: (a) the training-image count of train.csv and of the files; (b) every Path in their csv_data/*.csv resolves
   (after their CheXpert-v1.0 -> CheXpert-v1.0-small rewrite); (c) their test loader (dataset.py:192-218) yields 50 aligned + 50
   misaligned; (d) image sizes look like the small version (about 390 x 320). Record all four in STATUS.
5. Encoder: their model.py loads MedImageInsight from a local clone of the lion-ai MedImageInsights repository (MEDIMAGEINSIGHT_REPO).
   Use exactly that. Record SHA-256 of every weight file; compare with Microsoft's official release if reachable; record any
   difference and continue with the code's source.
5b. Released trained models (A62 addendum): search their repository (README, issues, releases), the paper and supplement,
   Hugging Face and the authors' pages for trained P11 heads/checkpoints. None were found at screening. If found: record the
   source and hashes, score each once on the two test sets as a DESCRIPTIVE check only. The gate always uses our re-runs.
6. Record GPU, driver, CUDA, versions and the hourly rate in STATUS ("P11 machine"). Start a spend clock. Budget cap US$5 (A62).

COMPETITOR RUNS (A62 protocol; paper wins over code)
7. Feature extraction once, MedImageInsight, into a fresh P11-only features_dir (never reuse another cache).
8. ERM* (benchmark check): method=standard, backbone=medimageinsight, use_cached_features=true, select_chkpt_on=bce, epochs=75,
   batch_size=64, 10 final runs (seeds 42-51). DCSM (target): method=dataset_score_matching, same settings, select_chkpt_on=fairness,
   --n_trials 50 (their GPSampler, validation only), then --n_eval_runs 10. If their code scores the test sets inside Optuna
   trials, record that and never read those numbers. FUTILITY (A59/A62): if DCSM final run 1 has misaligned AUROC < 0.640, stop DCSM
   ("failed by futility after 1 run") and skip runs 2-10. Save per-image test scores of every final run (100 rows each; csv.gz).
9. Gate: 10-run mean misaligned AUROC vs 0.890 within 0.05 (also vs 0.03); aligned (0.773) and fairness score (0.828) beside;
   ERM* vs 0.898 / 0.642 / 0.749 as the benchmark check. Crossed run x image bootstrap CIs (10,000; wtss.stats_crossed).
   Write results/replication/kina/gate.{json,md}.

OUR ARMS (A62; group flag = Drain; selection = validation fairness score; 10 seeds; crossed bootstrap)
10. Lung ROI as A51: primary template = mean torchxrayvision PSPNet lung mask over training images with Pneumothorax = 0 and Drain = 0,
    > 0.5, dilated 3 % of the side (report its area fraction and save the template PNG locally, not committed); secondary = per-image
    masks (empty -> whole image), labelled "secondary, no verdict". Report mean mask area per (Pneumothorax, Drain) cell.
11. Arms: a = mask_cmc on the frozen MedImageInsight features of template-masked images; b = DINOv2 ViT-B/14 @ 518 masked + mask_cmc;
    c = U-MtE (label-free; reported, not information-matched); d = EfficientNet-B0 trained on masked images (A20 recipe) + mask_cmc;
    plus ERM and "ROI masking alone" (DINOv2 + logistic head, masked vs unmasked), adapting p9_arms.py. Each test set scored once
    per seed. Aligned AUROC, misaligned AUROC and fairness score for every method.
12. Comparison: misaligned AUROC primary; a, b, d vs DCSM, Holm over 3; "beaten" only if the Holm-adjusted CI of the difference
    excludes 0 AND the arm's fairness-score mean is not below DCSM's; gate failed -> second-tier, descriptive. Write
    results/replication/kina/{comparison,arms}.{json,csv,md} and a section P11 in docs/REPLICATION_RESULTS.md.

RULES
13. Never change hyperparameters, seeds, metric, selection, test sets or tolerance beyond A62. Report results whichever way they go.
14. Speed (engineering only): DataLoader workers sized to the CPU, pinned memory, prefetching; no mixed precision, no TF32 change,
    no batch-size change.
15. Before every push: git pull --no-edit origin claude/festive-bohr-95evo5. Push to claude/festive-bohr-95evo5 only; no new
    branches, no pull requests. Commit after each finished stage; heartbeat in STATUS every 2 h, prefixed "P11 machine", with
    stage, spend and ETA. Never commit images, the dataset, features, checkpoints, weights or credentials.
16. When everything is pushed: one report to me (preflight results, gate, benchmark check, arms table, comparison, open
    questions, spend) and "P11 MACHINE DONE - safe to destroy" in STATUS. Then stop.
```
