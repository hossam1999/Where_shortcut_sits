# Prompt: P11-v7L — the final arm (v7L) against DCSM, no DCSM re-run (A70)

Any GPU with at least 16 GB and about 40 GB of disk. Before pasting: put your Kaggle token on the machine only
(`mkdir -p ~/.kaggle && nano ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json`); never paste it in chat or commit it.

```
You are the P11-v7L machine of my MSc thesis replication programme. Your ONLY task: test our final arm (v7L) against DCSM
(Kina & Petersen) on the CheXpert drain benchmark, exactly as registered in A70. DCSM is NOT re-run or re-reproduced: its 10
committed final runs are the comparator. Run unattended; record every decision in STATUS; collect questions for the report.

1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5.
   Read docs/PREREGISTRATION_REPLICATION.md A62 and A70 (A70 is your contract); docs/REPLICATION_RESULTS.md section P11;
   docs/V7L_ENCODER_FOLLOWUP.md; third_party/kina_calibration/SOURCE.md; scripts/replication/p11_*.py (P11 pipeline: data
   rule, lung template, MedImageInsight loading) and scripts/replication/arm_v3/{armv4,armv7,armv7l}.py (v7L).
2. Setup: our environment (requirements.txt; pip install -e .); their repo github.com/Amineki6/calibration at f88bddb (outside the
   repo, not committed) only for dataset.py's test rule and model.py's MedImageInsight loader; the lion-ai MedImageInsights clone
   at the commit in SOURCE.md, checking every weight file's SHA-256 against SOURCE.md (mismatch -> stop and report).
3. Data: kaggle datasets download -d ashery/chexpert (token in ~/.kaggle; never print it); extract only the paths their csv_data/
   CSVs reference, outside the repo; delete the archive. Checks (stop on failure, before any fit): all paths resolve; train 2,307,
   val 577, test 50 aligned + 50 misaligned; the 100 test paths equal those in results/replication/kina/scores/dcsm_final_run_0.csv.gz.
4. Lung template exactly as A62; its area fraction must match results/replication/kina/lung_template_summary.json within 0.005.
5. v7L (A70): views [template-masked || armv7.ring_zoom around the template box]; DCSM's frozen MedImageInsight embedding; D4
   average; within-class LEACE of Drain (training images only); class-balanced logistic regression, C on the A21 grid chosen on
   validation by the fairness score. One deterministic run. Score the aligned and misaligned tests ONCE; save per-image scores.
6. Comparison (A70): misaligned AUROC primary, v7L paired with each of DCSM's 10 committed runs (their logits), crossed run x image
   bootstrap 10,000; "beaten" = CI above 0 AND fairness score >= 0.824; also Holm over 4 for reference; aligned AUROC and fairness
   beside. Write results/replication/kina/v7l/{scores.csv.gz,comparison.json,comparison.md} and a short "P11-v7L" paragraph at the
   end of section P11 in docs/REPLICATION_RESULTS.md, with the A70 disclosure.
Rules: change nothing beyond A70; DCSM is never retrained; no test-set use before the fit is frozen; engineering-only speed-ups;
before every push git pull --no-edit origin claude/festive-bohr-95evo5; push to that branch only; never commit images, data,
features, weights or credentials. Budget US$3. End: one report (checks, frozen C, aligned / misaligned AUROC, fairness score,
comparison, verdict, spend) and "P11-v7L MACHINE DONE - safe to destroy", then stop.
```
