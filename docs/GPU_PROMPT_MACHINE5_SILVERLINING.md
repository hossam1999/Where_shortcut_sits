# Prompt: machine 5, all remaining P9 SilverLining work (A47, A49, A51, A52, A57)

Needs one GPU with **at least 48 GB** of memory (e.g. RTX A6000 48 GB, L40S 48 GB or A100 80 GB), at least 32 GB RAM and
about 100 GB of disk. Paste everything inside the code block.

```
You are MACHINE 5 of my MSc thesis replication programme. Your ONLY task is the remaining P9 work: SilverLining (Unnikrishnan,
Brudno, McIntosh, WACV 2026; code https://github.com/theidentity/SilverLining_WACV2026). Machines 3 and 4 have stopped or work on
other items on the same branch; do not touch their items.

READ FIRST
1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5
2. docs/PREREGISTRATION_REPLICATION.md: sections 1-2, A20-A21, A39, A47, A49, A51, A52, A57 (A57 governs you).
   third_party/silverlining/SOURCE.md and its patches; the P9 entries in docs/REPLICATION_STATUS.md and
   docs/REPLICATION_RESULTS.md (what machine 3 already ran). The registrations are the contract; if anything cannot be done as
   written, record why in STATUS, skip only that step and continue; collect open questions for me.

SETUP
3. SilverLining @ 785feb60feadd775ac7720256252aaeeed6087b4 with third_party/silverlining/port.patch only (for the released runs);
   separate clones for paper_settings.patch, paper_cleaning.patch and location_variant.patch. Their environment (torch 2.3.0,
   torchvision 0.18.0, Python 3.12) as SOURCE.md records. Our environment for the arms (requirements.txt; pip install -e .).
4. Data: pneumoniamnist_224.npz (MedMNIST+, zenodo 10519652; MD5 d6a3c71de1b945ea11211b03746c1fe1). Rebuild the A51 lung template
   (PSPNet lungs, mean over NORMAL training images, threshold 0.5, dilation 3 % of the side) and check it against
   results/replication/silverlining/lung_template* (area fraction and pixels); if it differs, record it and stop the arms only.
5. Record GPU, driver, CUDA and versions in STATUS ("Machine 5").

RUNS, in this order (seeds 10, 11, 12; metric = AUROC on the counter-shortcut half; selection = clean-validation AUROC, as coded)
6. A57 item 1, released defaults: their code exactly at its own defaults (patch 7, K spectral 1/128, alpha 0.5, 15 epochs, batch 64,
   everything else as released; port.patch only). pnu_spatial seed 10 FIRST; report its counter-shortcut AUROC in STATUS, then
   continue with the rest: all three variants x three settings x three seeds.
7. A57 item 2, diagnostics (findings only): the debiaser's own counter-shortcut AUROC; attention maps on 20 shortcut images per
   setting (send me a contact sheet), with the share of attention mass on the "R"/"L" patches; a synthetic patch-index test; a
   line-by-line list of port.patch changes with a statement that none touches the method; clean-validation AUROC per epoch and
   the selected epoch of every run (also for machine 3's runs, from their logs). Write results/replication/silverlining/
   diagnostics.md.
8. A57 item 3: the remaining A49 runs (released algorithm, paper settings) that machine 3 did not finish; the A52 paper-version runs
   (cleaning per paper_cleaning.patch, with the "R"/"L" pixel coverage of the masked patches reported); the location variant
   (A51 template centroids) for every configuration, ERM, "ROI masking alone" and arms a-d.
9. Gates: for every setting and configuration (released defaults, released algorithm + paper settings, paper version): 3-seed mean
   within 0.05 of 0.93 / 0.97 / 0.94 (also vs 0.03). Write results/replication/silverlining/gates.{json,md}.
10. Arms a-d as A47/A51 (template-masked; arm c U-MtE is the information-matched comparison). Comparison per A57: per setting,
    formal vs the passing configuration (if several pass, the one with the highest 3-seed mean clean-validation AUROC; Holm as
    A47); if none passes, second-tier vs the best of the three. Location-variant crossover table. State the A52 and A57
    disclosures with every result. Add everything to section P9 of docs/REPLICATION_RESULTS.md.

RULES
11. Never change hyperparameters, seeds, metric, selection or tolerance beyond what A49, A52 and A57 specify. Each test set is scored
    once per run. Report results whichever way they go.
12. Speed (engineering only): DataLoader workers, pinned memory, prefetching; run independent jobs side by side if memory allows
    and each job's step time stays within 10 % of solo. No mixed precision, no TF32 changes, no batch-size change.
13. Before every push: git pull --no-edit origin claude/festive-bohr-95evo5. Push to claude/festive-bohr-95evo5 only; no new
    branches, no pull requests. Commit after every finished run; heartbeat in STATUS every 2 h, prefixed "Machine 5", with runs
    done, spend and ETA. Never commit data, images, checkpoints, features or credentials.
14. When everything is pushed: one report to me (gates of all configurations, diagnostics summary, comparisons, location table,
    open questions) and "MACHINE 5 DONE - safe to destroy" in STATUS.
```
