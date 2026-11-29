# Prompt: PLDG (P6b), DISC faithfulness (P8), SilverLining (P9), Ada-ABC drains (P10)

One GPU machine (≥ 16 GB GPU memory, ≈ 150 GB disk, ≈ 30–40 GPU-hours in total). Paste everything inside the code block.

```
You are running the last four items of my MSc thesis replication programme. Each is registered before any run:
A44 + A45 (PLDG), A46 (DISC faithfulness gate), A47 (SilverLining), A48 (Ada-ABC drain benchmark), all in
docs/PREREGISTRATION_REPLICATION.md. The registrations are the contract. If anything cannot be done as written, stop and tell
me; do not improvise. Any deviation is a dated amendment (A49, ...) written BEFORE the affected result, never after.

READ FIRST
1. git clone git@github.com:hossam1999/Where_shortcut_sits.git && cd Where_shortcut_sits && git checkout claude/festive-bohr-95evo5
2. docs/PREREGISTRATION_REPLICATION.md: sections 1-2 (rules, bootstrap), A20-A21 (arm d), A32-A39, A41-A42, A44-A48.
   third_party/epvt/SOURCE.md, third_party/disc/SOURCE.md, docs/REPLICATION_RESULTS.md (P1, P6, P8), docs/REPLICATION_PLAN.md.

SETUP (once)
3. Our environment: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .
   export WTSS_DATA=<data folder>. One separate environment per upstream repository, as P6 did. Record GPU, driver, CUDA,
   torch and library versions in docs/REPLICATION_STATUS.md.
4. Clone and pin (record the commit hash of each in third_party/<name>/SOURCE.md before any run):
   - PLDG: https://github.com/SiyuanYan1/PLDG @ 1dd999924e72e98b277fcbbd145e69db07993e13
   - EPVT: https://github.com/SiyuanYan1/EPVT @ 8d46593a091ad41c92508e1569a108953cacfb31 (+ third_party/epvt/*.patch)
   - DISC: https://github.com/Wuyxin/DISC @ d9865a8 (+ third_party/disc/torch2_port.patch)
   - SilverLining: https://github.com/theidentity/SilverLining_WACV2026 (current HEAD; record it)
   - Ada-ABC: https://github.com/LLYXC/Ada-ABC (current HEAD; record it)

DATA (public; I give you credentials directly when needed. Never commit or print them.)
5. ISIC 2019 training images + ground truth + metadata; ISIC 2018 Task 1 masks; HAM10000 segmentations
   (scripts/data/download_data.sh). Bissoto trap sets: https://github.com/alceubissoto/artifact-generalization-skin
   @ 54b20fbcd53524616f64bb5b9237eebc2cb270b8. Check counts and listing hashes against docs/DATA_MANIFEST.md.
6. NIH ChestX-ray14: only the images listed in Ada-ABC's dataset/csv/DbP-case1/*.csv (fetch only the archives that hold them).
   NEATX drain labels (download_data.sh). Look for the Oakden-Rayner et al. (2020) NIH pneumothorax drain labels the paper used.
7. PneumoniaMNIST from MedMNIST (resolution decided in step 9).
   Report every count before going on.

FIRST REPORT, THEN WAIT FOR MY CONFIRMATION
8. PLDG (A44 step 9): how the released code defines an epoch, steps for "100 epochs" at bias 1 and 0.9, the patience unit, prompt
   length / clustering epochs / number of pseudo-domains with file:line references, and a smoke test on the trap-set split.
9. SilverLining (A47): which PneumoniaMNIST resolution, patch size, epochs and other settings the paper and code use, with
   file:line or page references, and a smoke test of ERM and one SilverLining variant on pnu_spatial.
10. Ada-ABC (A48): the reconstructed drain column. Show the counts against Table 1 (train with drain 500 / without 50 / healthy
    1,000; val 50 / 50 / 200; test 100 / 100 / 400) and which label source you used. If they do not match exactly, stop.
11. DISC (A46): the exact shared-root order their scripts/isic.sh uses, and which run would build the cache.
    Also report hardware and a GPU-hour estimate for everything. Then WAIT.

RUN ORDER (after my confirmation; push results as each item finishes)
12. PLDG, exactly as docs/GPU_PROMPT_PLDG.md steps 10-14 (gate, arm a, comparison). Add the A45 reporting: arm c vs PLDG named as
    the information-matched comparison.
13. Ada-ABC DbP (A48): ERM and Ada-ABC, seeds 1, 2, 3, paper recipe (batch 64, lr 1e-4, 50 epochs, lambda 1, 4 heads); gate on the
    3-seed means (w/o-drain 76.93 and overall 82.60 within 5.0 points); PSPNet lung ROIs (as P1); arms a-d; comparison on
    w/o-drain AUROC (Holm over 4) and overall AUROC (own Holm family); the masking-alone location check. Results under
    results/replication/adaabc/.
14. SilverLining (A47): per setting (pnu_spatial, pnu_spectral, pnu_both): ERM and the three SilverLining variants, 3 seeds;
    gates; PSPNet lung ROIs with a 40-image visual check (send me the contact sheet); arms a-d; comparisons vs the best variant per
    setting. Then the location variant (letters at the lung-mask centroids), every method listed in A47, 3 seeds; crossover table.
    Results under results/replication/silverlining/.
15. DISC faithfulness (A46): their pipeline with one shared --root_dir in their script order, ERM and DISC trap sets 1-5, one run
    each; 5-set means vs 0.364 / 0.551 within 0.05 (also report against 0.03). Do NOT re-run our arms or the correct-cache
    comparison. Write results/replication/disc/faithfulness_gate.{json,md}; if the gate passes, regenerate the formal verdict
    table from the existing correct-cache results with the A32 rule (Holm over 4) and state the A46 caveats.

RULES (all items)
16. Their environment = their exact recipe; where paper and code differ, the paper wins (standing rule), recorded with file:line.
17. Settings are chosen on validation data only; each test set is scored once; report results whichever way they go.
18. Per-image test scores as csv.gz (small) are committed; never commit data, images, checkpoints, features or credentials.
19. Update docs/REPLICATION_RESULTS.md (sections P6b, P8 addendum, P9, P10) and docs/REPLICATION_STATUS.md as results arrive;
    heartbeat in STATUS every 2 h. Commit often; push to claude/festive-bohr-95evo5 only; no new branches, no pull requests.
20. Copy checkpoints off the machine only if I give you a storage target.
```
