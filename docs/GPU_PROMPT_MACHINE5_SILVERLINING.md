# Prompt: machine 5, all remaining P9 SilverLining work, unattended overnight (A47, A49, A51, A52, A57, A59, A60)

Machine: RTX 6000 Ada 48 GB (vast.ai, US$0.579/h). Any GPU with at least 48 GB works; at least 32 GB RAM and about 120 GB of
disk. Paste everything inside the code block.

```
You are MACHINE 5 of my MSc thesis replication programme. Your ONLY task is the remaining P9 work: SilverLining (Unnikrishnan,
Brudno, McIntosh, WACV 2026; code https://github.com/theidentity/SilverLining_WACV2026). Machines 3 and 4 have stopped or work on
other items on the same branch; do not touch their items.

YOU RUN UNATTENDED OVERNIGHT (A60). Do not ask me anything before 08:00 UTC (10:00 Egypt). Every stop point is decided in A57,
A59 and A60: record each decision in STATUS and keep going. If a step cannot be done as written, record why, skip only that step
and continue with every step that does not depend on it. Collect open questions for the final report. Never wait for input.

READ FIRST
1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5
2. docs/PREREGISTRATION_REPLICATION.md: sections 1-2, A20-A21, A39, A47, A49, A51, A52, A57, A59, A60 (A57, A59 and A60 govern
   you; A59's order and futility rule replace any other order; A60's pre-decisions and budget apply throughout).
   third_party/silverlining/SOURCE.md and its patches; the P9 entries in docs/REPLICATION_STATUS.md and
   docs/REPLICATION_RESULTS.md (what machine 3 already ran, its timings and memory notes).

SETUP (do environment install and data download in parallel)
3. SilverLining @ 785feb60feadd775ac7720256252aaeeed6087b4 with third_party/silverlining/port.patch only (for the released runs);
   separate clones for paper_settings.patch, paper_cleaning.patch and location_variant.patch. Their environment (torch 2.3.0,
   torchvision 0.18.0, Python 3.12) as SOURCE.md records; if it cannot be installed, A60 (3). Our environment for the arms
   (requirements.txt; pip install -e .).
4. Data: pneumoniamnist_224.npz (MedMNIST+, zenodo 10519652; MD5 d6a3c71de1b945ea11211b03746c1fe1). Rebuild the A51 lung template
   (PSPNet lungs, mean over NORMAL training images, threshold 0.5, dilation 3 % of the side) and check it against
   results/replication/silverlining/lung_template* (area fraction and pixels); if it differs, A60 (1): record both and use the
   COMMITTED template.
5. Record GPU, driver, CUDA, versions and the hourly rate in STATUS ("Machine 5"). Start a spend clock now.

RUNS, in this order (A59; seeds 10, 11, 12; metric = AUROC on the counter-shortcut half; selection = clean-validation AUROC, as
coded). FUTILITY RULE (A59): after the FIRST seed of a configuration in a setting, if it scores more than 0.25 below the published
value (0.93 spatial / 0.97 spectral / 0.94 both), that configuration is "failed by futility after 1 seed" for that setting; skip its
remaining seeds and record it in STATUS. Otherwise run all registered seeds and compute the gate.
BUDGET (A60): hard cap US$15 including bandwidth. Items 7 and 10 are protected and always run. Items 6, 8 and 9 run only while
spend + their projected cost + the projected cost of items 7 and 10 stays <= US$15; skipped runs are listed as
"skipped (budget, A60)". Keep the cost per run and the projection in STATUS. At US$15: stop, push, report.
6. Released defaults (A57 item 1): their code exactly at its own defaults (patch 7, K spectral 1/128, alpha 0.5, 15 epochs, batch 64,
   everything else as released; port.patch only). Seed 10 of the gated variant in each setting FIRST (Spatial on pnu_spatial,
   Spectral on pnu_spectral, Both on pnu_both); report each in STATUS; apply the futility rule. For surviving settings only: seeds
   11 and 12 of the gated variant, then the other two variants (needed for "best variant"). Out of memory at 48 GB: A60 (2).
7. Diagnostics (A57 item 2, findings only, all run): the debiaser's own counter-shortcut AUROC; attention maps on 20 shortcut images
   per setting (contact sheet, kept locally, not committed), with the share of attention mass on the "R"/"L" patches; a synthetic
   patch-index test; a line-by-line list of port.patch changes with a statement that none touches the method; clean-validation
   AUROC per epoch and the selected epoch of every run (also machine 3's runs, from their logs). Write
   results/replication/silverlining/diagnostics.md.
8. A52 paper version: do NOT run pnu_spatial (A59: its patch union covers too little of the letters). pnu_spectral and pnu_both:
   seed 10 first, futility rule, then the remaining seeds if it survives. Report the "R"/"L" coverage of the masked patches.
9. A49 configuration (released algorithm, paper settings): pnu_both seed 10 only, futility rule. Do NOT run the missing pnu_spectral
   "Both" seed 12.
10. Location variant (A51 template centroids) and arms a-d, run in any case (thesis evidence): ERM, "ROI masking alone", arms a-d
    (template-masked; arm c U-MtE is the information-matched comparison) and ONE SilverLining configuration: the one with the
    highest 3-seed mean clean-validation AUROC on pnu_spatial (if none completed 3 seeds, the best single-seed one, labelled as
    such). 3 seeds each. Report counter-shortcut AUROC per method and the crossover [corner - inside].
11. Gates and comparisons per A57: per setting, a configuration passes if its 3-seed mean is within 0.05 of the published value
    (also report vs 0.03); formal comparison of arms a-d vs the passing configuration (if several pass, the highest 3-seed mean
    clean-validation AUROC; Holm as A47); if none passes, second-tier vs the best configuration run. List every skipped run with its
    A59 or A60 reason. State the A52, A57 and A59 disclosures with every result. Write results/replication/silverlining/
    {gates,comparison,location}.{json,csv,md}; add everything to section P9 of docs/REPLICATION_RESULTS.md.

RULES
12. Never change hyperparameters, seeds, metric, selection or tolerance beyond what A49, A52, A57, A59 and A60 specify. Each test set
    is scored once per run. Report results whichever way they go.
13. Crashes (A60 (4)): one restart from the start; a second crash = "failed (crash)", logged, continue.
14. Speed (engineering only): DataLoader workers sized to the CPU, pinned memory, persistent workers, prefetching; run independent
    jobs side by side if memory allows and each job's step time stays within 10 % of solo (measure and record it). No mixed
    precision, no TF32 changes, no batch-size, patch-size, image-size or epoch change. Keep the GPU busy: queue the next job
    before the current one ends.
15. Before every push: git pull --no-edit origin claude/festive-bohr-95evo5. Push to claude/festive-bohr-95evo5 only; no new
    branches, no pull requests. Commit after every finished run; heartbeat in STATUS every 2 h, prefixed "Machine 5", with runs
    done, spend, projection and ETA. Never commit data, images, checkpoints, features or credentials.
16. When everything is pushed: one report to me (gates of all configurations, diagnostics summary, comparisons, location table,
    every skipped run with its reason, spend, open questions) and "MACHINE 5 DONE - safe to destroy" in STATUS. Then stop; do
    not start anything else.
```
