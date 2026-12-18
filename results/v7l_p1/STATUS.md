# P1 machine — running log (A71, docs/PREREGISTRATION_V7L_P1.md)

Machine: Vast.ai, 1 × Tesla V100-SXM2-32GB, 7 effective CPU cores, 440 GB RAM, US$0.1865/h (instance started 2026-12-15 13:31 UTC).
Budget: US$12 for Parts 1 and 2. Spend is logged here every 2 h.

## Fixed inputs (recorded before any feature is extracted)
- PanDerm code: github.com/SiyuanYan1/PanDerm @ fd7a807 (/workspace/third_party/PanDerm).
- PanDerm-Large weights `panderm_ll_data6_checkpoint-499.pth` (Google Drive link in PanDerm's README), 1,418,820,654 bytes,
  **SHA-256 23405e92f853c6f7ac9da80ccf4cfde84d4feb22cd9d7b98c7e850e3875554b2**.
- BCN20000 as released with PanDerm (their Google Drive archive): `bcn20000.csv` 12,413 images (train 9,930 / val 1,241 /
  test 1,242), 9 classes; images under /workspace/data/p26_panderm/bcn/BCN20000/images.
- Python 3.12, torch 2.11.0+cu128, timm 1.0.30 (as P26), scikit-learn 1.9.1 (repo requirements.txt).

## Deviations
- **2026-12-15 (before any P1 feature, fit or score; no P1 score seen) — lesion U-Net retrained.** The registration fixes
  "the shared lesion U-Net masks used in P26 (`masks224`); no new mask model". Neither P26's `masks224` nor the U-Net
  weights (`unet_resnet34_384.pt`) exist outside the earlier machines (the repository records that they were never archived:
  results/rerun_2026-09-28/SUMMARY_archived_reruns.md). With the author's OK (2026-12-15), the U-Net is retrained with the
  unchanged `scripts/data/train_lesion_unet.py` (ResNet-34 U-Net, 384 px, 25 epochs, ISIC 2018 Task 1 + HAM10000 manual
  masks, the same 10 % held-out groups, seed 0) and `masks224` is rebuilt for BCN20000 (`p26_panderm/arms.masks`) and for
  the CBDebug images (`p16_cbdebug/arms.py`) with P26's / P16's unchanged code. The new held-out Dice is reported beside the
  earlier one. Consequence: lesion-masked and ring-zoom features (R2–R7) and disc placements (E2, E3) come from masks that may
  differ slightly from P26's / P16's; R0 / R1 (whole image) are unaffected. Matching line appended to A71.

## Log
- 2026-12-15 13:55 UTC — setup: repo cloned, PanDerm @ fd7a807, weights hashed, BCN20000 unpacked; ISIC 2018 / 2019
  and HAM10000 masks downloading for the U-Net; CBDebug trap-set images being fetched (p16_cbdebug/data.py).
- 2026-12-15 13:59 UTC — environment: torch 2.11.0+cu128 (repo pin) has no kernels for the V100 (sm_70); replaced by the same torch
  2.11.0 built for CUDA 12.6 (engineering only; before any feature). Unit tests `tests/test_v7l_p1.py`: 5 passed.
- 2026-12-15 14:03 UTC — LP features (whole image, their forward_features): 12,413 images, 134 s. Validation check against P26's
  recorded probe validation metrics (re-split 4): ΔW-F1 −0.0001, ΔBACC 0.0000, ΔAUROC 0.0000 (no test image used).
- 2026-12-15 14:49 UTC — lesion U-Net retrained (unchanged script, 25 epochs): held-out Dice mean 0.941 (median 0.965; HAM10000
  0.951, ISIC 2018 0.902; n = 1,253 held-out images). Earlier machine-2 run: 0.939 at epoch 19 (REPLICATION_STATUS.md).
  masks224 rebuilt for BCN20000 with `p26_panderm/arms.masks`: mean lesion area 0.359 of the frame, 0 empty masks.
- 2026-12-15 15:28 UTC — v7 features (masked ‖ ring_zoom, D4) for all 12,413 images (~38 min, GPU-bound, fp32).
- 2026-12-15 15:30 UTC — **E0 passed** (e0_checks.md): re-splits lesion-disjoint (0 shared lesions), released split 1,123 test
  images with a training lesion; only `mvig_any` passes the ≥ 3 rule in every split (`mvig_in_roi`, `inkmark_in_roi` fail for
  some class); R0 refitted here reproduces P26's released-split probe to 4 decimals (max |Δp| 0.006). No P1 test score had
  been seen before E0 (R0's released-split score, already known from P26, is its one P1 scoring).
- Spend: 1.98 h × US$0.1865 = **US$0.37** (15:30 UTC).
- 2026-12-15 16:20 UTC — engineering: E1's GPU head fits were starved by two concurrent feature extractions (2 fits in ~50 min);
  the extractions were paused (SIGSTOP) while E1 ran. The paused E3 extraction was terminated by its shell; its finished files
  (clean, disc outside) were kept and only the missing disc-inside set is recomputed (e3.py feats now skips existing files).
- 2026-12-15 17:04 UTC — **E1 done** (e1_summary.md): N1 (R7 − R0, W-F1) +0.0096 [−0.0063, +0.0281] → not improved;
  N2 (R7 − R5, W-F1) +0.0009 [−0.0057, +0.0072] → not improved (97.5 % lesion-level intervals). Every R5 / R6 / R7 eraser used
  `mvig_any` only (the other two flags fail the ≥ 3 rule). Disc extraction for E2 resumed 17:06.
- Spend: 3.58 h × US$0.1865 = **US$0.67** (17:05 UTC).
- **2026-12-15 17:50 UTC — deviation (order only; author's decision): Part 2 runs may proceed in parallel with the remaining Part 1
  experiments** (E2, E3) instead of after E0–E4 are pushed. P1 scores seen at this point: E0, E1, E4 (E2, E3 not yet scored). No Part 2
  element (arms, grid, flags, splits, endpoints, validation, targets) is changed; the E6 / E7 targets were recorded in targets.md
  before any E6 / E7 run. Matching line appended to A71.
- 2026-12-15 17:50 UTC — engineering: GPU work is scheduled in phases so that no job starves: head fits (latency-bound, ~20 % GPU
  each) run several at a time, feature extractions (GPU-bound) one at a time and never beside fits. Optional `FIT_DEVICE=cpu`
  (`cpufit.py`): the same FastLR / LEACE code with the device as a parameter, for small fit jobs on idle CPU cores; check on re-split
  0 validation: identical choice and validation score (R7: C 0.001, LEACE on mvig_any, 0.725753 on both devices).
- E4 done (17:30; e4_summary.md). E5 data: the PAD-UFES-20 split rebuilt from the Kaggle mirror's metadata.csv (SHA-256 e5c17821…,
  differs from P27's Mendeley file 14d14523…, whose Cloudflare-protected download was not reachable) reproduces P27 exactly: 1,608 /
  345 / 345 images, 964 / 204 / 205 patients, the same 345 test images as P27's committed scores.
- E7: the DermLIP weights on Hugging Face are gated (HTTP 401 without a token); HF_TOKEN is not set on this machine. The author must
  accept the gate and set HF_TOKEN; the machine does not accept licences. The Derm1M benchmark archive (Google Drive) refused the
  download at 17:39 (quota / permission); retried later.
- 2026-12-15 18:00 UTC — the author's A71 amendment 2 (commit 592aa91: Part 2 beside E2–E4, **E1–E4 keep GPU priority**) records
  the same decision as the 17:50 amendment line above (that line is a duplicate; append-only, so it stays). Scheduling to honour the
  priority (`/workspace/chain3.sh`, machine-only): Part 2 fits use `FIT_DEVICE=auto` — the device is read from a file before each
  fit; it says `cpu` (nice 19, 2 threads) while E2 / E3 or any feature extraction uses the GPU, `cuda` afterwards; CPU and GPU fits
  give the same probabilities (checked). Part 2 feature extractions (E5, E6 gate + features, E8 MONET scores, E9 mask features) run
  one at a time only after E2 / E3 finish. Started: E9 annotation budget on E1 (CPU). Scripts added: e6.py (gate with PanDerm's
  unmodified linear_eval.py on HAM_clean.csv; arms on their split and five lesion-disjoint re-splits), e8.py (MONET concept scores
  with the tutorial's prompts, reference prompts and temperature; prevalence-matched flags; R7 refits on E1 / E2 folds).
- 2026-12-15 18:05 UTC — **E7 cannot be done as written → stopped, not run (registration: STOP and report, no improvising).**
  (a) DermLIP's splits: the benchmark archive linked in Derm1M's README (Google Drive id 1w8Tf74YrHusMqbk72WQjtnninKWTCapu, holding
  `data/meta/{HAM,PAD,F17K,Daffodil}-LP.csv`) returns HTTP 404 (retried 17:39 and 18:05); the repository @ 92d8fa9 ships no split
  csv. (b) DermLIP weights `redlessone/DermLIP_ViT-B-16` and `redlessone/DermLIP_PanDerm-base-w-PubMed-256` are gated on Hugging Face
  (HTTP 401 without a token; HF_TOKEN not set; the machine accepts no licence). The published targets stay recorded in targets.md.
  E7 becomes possible only if the author supplies both their split files and access to the weights.
- 2026-12-15 18:10 UTC — DermLIP weights: the author obtained gate access on Hugging Face (the machine accepted nothing); downloaded
  over SSH to /workspace/data/p1_dermlip/hf (not committed): DermLIP_ViT-B-16 @ 2509ca1, open_clip_model.safetensors SHA-256 727b22532b30d027447563d775cbc9b46188ad952c79b0e117eb970efa6bfbfb;
  DermLIP_PanDerm-base-w-PubMed-256 @ b455d4c, SHA-256 c01315cc8bda77decb7bfaaafaf4668979d065d0ded33c1cb42108cd8d56fedf. **E7 stays stopped**: their benchmark splits
  (`data/meta/*-LP.csv`) are still unavailable (Google Drive archive 404; not in the model repos; the gated Derm1M dataset repo is the
  pretraining corpus and lists no LP split files). E7 runs only if the author supplies the split files.
- **2026-12-15 18:35 UTC — deviation (E7 splits; author's suggestion; no E7 run or score exists):** E7 is re-opened with the HAM10000
  and PAD-UFES-20 linear-probe splits of the same group's later DermFM-Zero benchmark (github.com/SiyuanYan1/DermFM-Zero @ c9f3d6a,
  README → Google Drive folder 1lH53xfkdkBLSMDn6WShjCRV9gi7xQTvM, `linear_probe.zip` SHA-256 7cd4b5f95501d93d2352dae3a4b8496a7a66e641e803ed7a11f7405a7ba1b8e6; HAM-official-7-lp/meta.csv
  SHA-256 c68a878c755302ca52da7fec24378572bbff151c2816819972408e486fe77c35, 8,012 / 500 / 1,503; pad-lp/meta.csv SHA-256 dc636c1908c052e15b6a08d60f1ec009e3010f38ca6944e2d52e7a7b926d159d, 1,493 / 344 / 461), because Derm1M's
  own archive is gone. Evidence they are Derm1M's benchmark splits: DermFM-Zero's released 100 % linear-probe outputs for both
  DermLIP models (statistic_reproduce/reference_outputs) give HAM .8507 / .8836 and PAD .7592 / .7412 vs Derm1M Table 3 .852 / .881
  and .761 / .740. Everything else as registered: Derm1M's linear_eval.py unmodified (script/linear_prob_benchmark.sh settings),
  released DermLIP weights, accuracy, full-shot, gate 0.05 per dataset × model. Interpretation fixed now: the comparator is each
  DermLIP model; primary R7 − DermLIP probe on accuracy for each reproduced dataset × model, Holm over those pairs; HAM also on the E6
  re-splits (descriptive). HAM images are byte-identical to E6's (10,015 / 10,015 MD5), so R7 / R5 reuse E6's features; PAD uses P27
  prep's features of the same images; PAD has no artifact flags (R7 / R5 erase nothing there). Fitzpatrick17k and Daffodil are not
  in this benchmark's linear-probe set → skipped and listed. Matching line appended to A71.
- 2026-12-15 20:55 UTC — **E3 done** (finished 20:01; descriptive, P16 stands): e3_scores.csv.gz, e3_chosen.csv, e3_comparison.csv,
  e3_summary.md. Original task: R7 − R5 (seven flags) AUROC +0.0021 [−0.0064, +0.0109]. Location (train_env validation, primary):
  outside R7 − R5 disc + 7 flags +0.0123 [−0.0112, +0.0443]; inside +0.3096 [+0.1652, +0.4148]; under P16's reversed validation both
  ≈ 0 (−0.0036, −0.0025). E2 at 124 log lines (rs4, last re-split). Part 2 bg budget fits on CPU (nice 19). Spend US$1.37.
- 2026-12-15 21:10 UTC — **A72 received** (author's decision, 114dcdc; no E6 / E7 score of our arms exists — none has been computed
  on this machine either). Hold applied at 20:59: the Part 2 chain was replaced (chain3b → chain3c) without `e6.py run`,
  `e7.py resplit` and `e7.py run`; the competitors' gate runs (`e6.py gate`: PanDerm's linear_eval on HAM_clean.csv; `e7.py gate`:
  Derm1M's linear_eval with both DermLIP models on the DermFM-Zero LP splits) and the HAM feature extraction (`e6.py feats`, no
  scoring) stay. E2 keeps GPU priority. E5, E8, E9 unchanged.
  **v8 implementation, fixed before any v8 fit** (scripts/replication/v8): `v8feats.py` — every encoder pooled as v7 (last-4-block
  CLS+mean, D4): PanDerm-Large (masked / ring from P1's v7.npy; whole, wide new), DermLIP PanDerm-B image tower (same CAE ViT class,
  same pooling, DermLIP's own transform), DINOv2-L/14 (torch hub; get_intermediate_layers n=4, norm; PanDerm's LP transform); wide =
  ring_zoom with side 1.5 × bbox. v8-aug overlay = wtss.synthetic.draw_generic_artifact line for line with every element centred
  inside the lesion (the registration's "inside the lesion"; the library has no disc), key = image name. `v8dev.py` — 55
  configurations (48 = 4 view sets × 4 encoder sets × LR τ ∈ {0, 0.5, 1}; 3 MLP on the top-3 view × encoder sets; 4 within-class
  LEACE on the top-4), the head choices (C, MLP epochs) on each validation fold, tie rule as registered; test rows never used.
  Order: Part 2 extractions → v8 BCN extractions (Part 2 fits on CPU meanwhile) → v8 development fits. Spend US$1.42 (cap US$20).
- 2026-12-15 21:25 UTC — **E2 done (21:21) — Part 1 (E0–E4) complete.** Inside reversed-test AUROC, training-environment validation
  (primary, Bonferroni over 2, 97.5 % lesion-level): **L1** R7_df − R0 +0.3691 [+0.3368, +0.4048] → improved; **L2** R7_df − R5_df
  +0.2528 [+0.2266, +0.2838] → improved. Clean-test AUROC beside: R7_df 0.8390, R0 0.8495, R5_df 0.8707 (R5's validation chose
  mask_cmc off in every fold, so R5_d = R5_df = R4). Outputs: e2_scores.csv.gz, e2_comparison.csv, e2_arms.csv, e2_data.json,
  e2_summary.md; chosen.csv / flags_used.csv updated with E2 rows. Part 2 extractions now running (GPU); spend US$1.46.
- 2026-12-15 21:32 UTC — **A72 amendment 1 received** (2b03cb3; no v8 fit, no confirmation score, no results/v8 file exists).
  Paused at 21:30: the E9 budget jobs (budget1 at 3 of 75 iterations, budget2 at 4) are suspended with SIGSTOP (resumable, state kept);
  the Part 2 chain (chain3c) and the queued v8 chain (chain4) are stopped. Not yet run and now paused: e5 feats / run, e6 feats, e8,
  e9 maskfeat / mask / budget_summary / calib. Still running: `evaluate.py prep` of P27 (PAD-UFES-20 masks and disc placements),
  because the v8 / v8L PAD location re-run needs it; no scoring. New order (chain5): v8 BCN extraction (PanDerm whole / wide, DermLIP
  PanDerm-B ×4 views, DINOv2-L ×4 views) → v8 development (55 configurations, train / val folds only) → selection → freeze and push
  → confirmation extractions (HAM, PAD, location renders; competitor gates) → one scoring of T1–T5 for v8 / v8L and the location
  tests → docs/V8_RESULTS.md → report before resuming Part 2. Spend US$1.49.
- 2026-12-15 21:53 UTC — **v9 registered** (docs/PREREGISTRATION_V9.md; A72 amendment 2) on the author's delegation in chat
  ("If this failed I have no problem to search for other solutions from papers or repos or novelties" — "No go by yourself"), before
  v8 is frozen and before any confirmation score of any arm (none exists). v9 = LoRA fine-tuning of PanDerm-Large on v7's views,
  developed on BCN validation folds only, run whatever v8's outcome, after the v8 / v8L confirmation. v8 BCN extraction running
  (PanDerm whole / wide). Spend US$1.56.
- 2026-12-15 22:01 UTC — v9 code (scripts/replication/v8/v9.py) smoke-tested on 320 BCN training images for 2 epochs (code / speed check only; not
  logged as development, no selection use; peak GPU 15.4 GB). On the author's instruction in chat ("If it can be run in parallel go
  for it"), **v9 development (2 learning rates × rs0–rs4, train / val folds only) now runs in parallel with the v8 BCN extraction** on
  the same GPU (time-shared; both slow down; neither reads a test fold). Order of confirmations unchanged: v8 / v8L first. Spend US$1.59.
- 2026-12-16 23:49 UTC — **v10 registered** (docs/PREREGISTRATION_V10.md; A72 amendment 3) at the author's request, before any
  confirmation score of any arm (none computed or seen). v10 = lesion-gated attentive probe on frozen PanDerm-Large tokens. Running:
  v8 DINOv2 extraction (last v8 encoder), v9 development (run 2 of 10). Spend US$1.92.
- 2026-12-16 23:53 UTC — Author: "Start this solution only if V8 and v9 failed." The v10 BCN token extraction (started 23:50)
  was stopped before writing any output (partial temp file deleted); v10 development not started. v10 is now conditional
  (PREREGISTRATION_V10.md Amendment 1; A72 amendment 4). Running: v8 DINOv2 extraction, v9 development. Spend US$1.93.
- 2026-12-16 00:14 UTC — Overnight automation (author asleep): v8 is frozen automatically by its registered rule when selection
  ends (freeze.py: selection.json + code commit → frozen.json, pushed), then competitor gates (E6 / E7), HAM features, v8 confirmation
  extraction, T1–T5 and location scoring (each once, pushed). v9: selection + freeze when development ends, then T1–T3 → T5 → T4,
  the v10 condition (A72 am. 4), then the location tests. Engineering change before any v8 fit: within-class LEACE in v8dev / v8conf is
  armv4.leace computed with thin factors instead of dense d × d products (identical outputs on test data, max |diff| 0.0; avoids GPU
  memory exhaustion beside v9; CPU fallback). v9 confirmation code added (v9.py score / loc). Spend US$2.0.

- 2026-12-16 01:25 UTC — v8 BCN extraction complete (pd whole/wide 0.27 s/img, DermLIP ×4 views 0.14 s/img, DINOv2-L ×4 views
  0.67 s/img shared with v9). v8 development stage A (LR, τ ∈ {0, 0.5, 1}, folds rs0–4 train/val only) running since 01:19.
  v9 development at lr 1e-4 rs2. No confirmation score of any method exists. Spend US$2.2.

- 2026-12-16 03:55 UTC — v8 development stage C (within-class LEACE on the top-4 A/B configurations) failed on its first fit: GPU memory
  (dense d × d eigendecomposition at d = 22,528 beside v9) and a bug in the CPU fallback (the retry passed GPU tensors). Stage C had
  logged no row; the select step started by the chain was killed before writing selection.json; nothing was frozen or scored. Engineering
  fix only: v8dev.leace now computes the same map from the n × n Gram matrix (S^p = c^p I + Q diag(lam^p − c^p) Q'), no d × d matrix;
  checked against armv4.leace: max |diff| ≤ 2.4e-7 on synthetic data (n < d, n > d, n = d; GPU and CPU paths) and 6.0e-8 on real BCN
  features (V2|pd, rs0, eligible flags; erasure changes values by up to 1.33); peak 6.5 GB at d = 22,528. Configurations, folds, flags
  and selection rule unchanged. Stage C and selection re-run; v8 freeze follows. No P1 / v8 / v9 / v10 confirmation score exists.

- 2026-12-16 07:25 UTC — v8 frozen 04:26 (65762d4: V2|pd+dl|lr τ 0.5|no eraser, mean val W-F1 0.6973; tie rule over 8 configurations within
  0.002). Gates pushed (f23f1d0): E6 PanDerm probe their code W-F1 0.9225 vs paper 0.8252 → gate not reproduced (T1 descriptive); E7 DermLIP
  gates reproduced. v8 / v8L T1–T5 scored once (439f026): T2 v8 beats both DermLIP probes (Holm), v8L beats ViT-B-16 only; T3 (PAD) not
  beaten by either (v8 351/461 correct = DermLIP ViT-B-16 351/461, predictions agree on 79.8%; no PAD flag eligible, so v8L = v8 on T3).
  T4 v8 +0.018 W-F1 vs R0, T5 +0.041 vs R0 (reported). Under A72 am. 4, v8/v8L do not beat every reproduced T1–T3 comparator. v8 location
  tests running; v9 development continuing (lr 3e-4 grid). Spend US$3.31.

- 2026-12-16 11:20 UTC — v9 frozen 09:14 (a015ab6, lr 1e-4, mean val W-F1 0.7125 vs 0.7101). v9 T1–T3 scored once: T1 +0.017 W-F1
  (descriptive, gate not reproduced); T2 beats both DermLIP probes (Holm); T3 (PAD) not beaten (−0.011 vs DermLIP ViT-B-16, +0.011 vs
  PanDerm-B). T5 +0.054 W-F1 vs R0 (reported). Author decision (A72 am. 5, appended to the registration): v9 failed, so v9 T4 (stopped
  mid-run, no T4 score computed) and the v9 location tests are not run. A72 am. 4 condition met (v8 / v8L and v9 both fail): v10 starts now.

- 2026-12-16 12:00 UTC — v11 registered (A72 am. 6, docs/PREREGISTRATION_V11.md): per-task selected multi-encoder probe (PanDerm-L,
  DermLIP PanDerm-B, DermLIP ViT-B/16 × views, chosen on each task's validation split), run only if v10 fails. Designed after v8 / v8L /
  v9 T3 failures were seen (stated in the registration); no v10 confirmation score exists. v10: BCN token extraction running.

- 2026-12-16 12:40 UTC — Author decision (A72 am. 7): previously registered v11 renamed v12 (docs/PREREGISTRATION_V12.md), runs only on
  the author's go-ahead. New v11 = the author's design (V11_AGENT_PROMPT, kept outside Git): code prepared and tested on synthetic data
  now; registration, extraction, fits and scoring only after v10's T1–T3 verdict shows a failure. v10 running (BCN tokens).

- 2026-12-16 13:00 UTC — Author decision (A72 am. 8): run everything in parallel, no waiting. v10 continues (development); v11
  (author's design) and v12 (per-task multi-encoder probe) start now, each frozen before its own confirmation scores.

- 2026-12-16 11:35 UTC — Correction: the times written in the preceding entries "12:00", "12:40", "13:00", "13:45" were estimates and
  are wrong; those entries were made between 11:15 and 11:35 UTC (see git commit times). Content and order unchanged.

- 2026-12-16 11:45 UTC — v12 (A72 am. 8) code pushed (164cefb): v12.py and the DermLIP ViT-B/16 "dlv" pooling in v8feats (check: last-block
  CLS through ln_post @ proj equals the model's own image embedding, max |diff| 0.0). Feature extraction running (BCN dlv first, then HAM, PAD,
  location renders); smoke test on BCN rs0 train / val slices, then freeze (results/v12/frozen.json) before any v12 score. Clock note: the
  machine clock reads ~11:45 UTC now; the timestamps "~12:00", "~12:40", "~13:00" in A72 am. 6–8 and the matching STATUS lines are
  ~1–1.5 h ahead of the actual UTC time (ordering of events is unaffected).

- 2026-12-16 11:47 UTC — Author: "if v10 can run in parallel with any other experiment go for it". Engineering only: v10
  development (one serial process, 1 of 20 fits logged: M4_gate0 rs0) stopped mid-fit (rs1, nothing logged) and restarted as four
  processes, one per configuration (/workspace/orch/v10_devpar.py: same v10.fit, splits, logging; the logged rs0 fit is kept), and v10
  confirmation token extraction (v10.py ext, features only, no scoring) started now; select → freeze (+push) → score → loc follow
  automatically (chain10). Design, grid, selection rule unchanged. v11 G-block extraction and v12 extraction running in parallel.

- 2026-12-16 13:36 UTC — v12 frozen (f27c254; code e91cde2) after a smoke test on BCN rs0 train / val slices (no test data). Engineering
  changes, none affecting the registered menu, head, C grid or selection rule: (1) features: BCN / HAM / PAD dlv and the missing pd / dl
  "whole" files extracted with v8feats (D4, fp16); the first extraction run died on the container's thread limit (no output lost),
  relaunched with OMP/MKL/OPENBLAS threads 4 and 3 loader workers; (2) scoring is split into one worker per split (13 for T1-T5, 12 for the
  location tests; 3 in parallel per phase) that save predictions once (/workspace/data/v12/preds, refusing re-runs), then one analysis
  step computes the bootstrap contrasts, Holm and verdicts; the once-markers (results/v12/scored) are written before any worker starts;
  (3) a joint (all options x C in one L-BFGS) solver was tried on a BCN train / val slice and rejected (slower, looser convergence than
  separate FastLR fits; max |dP| up to 0.08); the registered per-option FastLR fits are used. Cost note: under the current load (v10 / v11
  jobs in parallel) one 105-fit selection on 1,500 training rows took 40 min, so v12's 25 selections may take many hours.

- 2026-12-16 14:04 UTC — v11 failed the primary criterion at T3 (A 0.764 vs DermLIP ViT-B/16 0.761, not beaten; T2 beaten twice); location tests
  not run (author: no dead-end runs). v12 scoring; v10 developing (4 processes). Spend US$4.58.

- 2026-12-16 15:25 UTC — v13 (DermFM-Zero-Open + v8 local + contrast) failed the primary at T3 by a narrow margin: A 0.798 vs DermLIP ViT-B/16
  0.761, Holm p 0.054. HAM beaten twice. Open probe reproduced exactly (HAM 0.8955, PAD 0.8026). Location not run. Spend US$4.83.

- 2026-12-16 15:27 UTC — v12 location workers (BCN E2) paused with SIGSTOP (engineering only, no result changes; pids recorded in
  logs) so that v12 T1–T3 and v10 scoring get the CPU; they resume after v12's T3 verdict, or are reported unrun if T3 fails. v12 agent
  estimates 12–24 h for all v12 selections at the current load.

- 2026-12-16 16:00 UTC — v14 scored: the thesis rule is met for the first time (beats both DermLIP probes on HAM and PAD, Holm over 4; PAD 0.811
  vs 0.761, Holm p 0.003). v14's own primary (vs DermFM-Zero-Open) is not met, and the correction adds nothing over its G+L base
  (PAD −0.011). Strongly adaptive: v14 was designed after v13's test scores of that base. Spend US$4.94.

- 2026-12-16 16:10 UTC — author: v14 is the winning solution so far; keep trying further versions. The PAD patient-disjoint check
  runs later (if later versions all fail, on v14).

- 2026-12-16 16:22 UTC — v15 stopped in development: PAD validation pilot 277 / 344 vs the required 279 (base 275). No test set used.

- 2026-12-16 17:59 UTC — v16 scored: 5 / 6 under the author's rule; fails PAD vs DermFM-Zero-Open (377 vs 370 / 461, Holm p 0.35), like v14. v10 scored (17:56): T3 not beaten (0.748). Spend US$5.31.

- 2026-12-16 18:39 UTC — v17 (agent-designed) scored: 5 / 6; PAD vs Open 376 vs 370 not beaten. Best unseen-patient PAD so far (+2.6 pt vs Open, p 0.0002).

- 2026-12-16 19:29 UTC — **v19 (v17 + clinical metadata) SUCCESS 6 / 6**: PAD 405 vs Open 370 / 461; HAM 93.55 %; unseen patients 85.0 % vs 77.2 %. Labelled image + metadata vs image-only probes.

- 2026-12-16 19:34 UTC — v18 (image only) 5 / 6: PAD 379 vs Open 370 (p 0.23). Image-only search continues (fine-tuning next).

- 2026-12-16 19:57 UTC — image-only search after v18 (fine-tuning, ensembles, PanDerm-L, multi-scale, k-NN): no development gain over v17; nothing test-scored (results/v20/STATUS.md).

- 2026-12-16 21:12 UTC — image-only search round 2 (lesion-pooled DermFM-Zero tokens, 448 px, hierarchical specialist, ensembles): no development gain; ceiling ~81–82 % on PAD traced to SCC / BCC / ACK; nothing test-scored.

- 2026-12-16 21:19 UTC — **v23 (mask-free image + metadata) SUCCESS 6 / 6**: PAD 407 vs Open 370 / 461; HAM 92.42 %; unseen patients 85.0 %. Write-up addendum in docs/V19_RESULTS.md.

- 2026-12-16 21:19 UTC — v12 scored (18:05): T3 not beaten vs DermLIP ViT (0.794 vs 0.761, Holm p 0.068). The paused v12 location workers (held for a T3 pass) were terminated; v12 location is reported as unrun.

- 2026-12-16 23:03 UTC — A73 Step 1 done (descriptive): 1a probe + metadata baselines (results/final/step1a.csv), 1b PAD E5 location test (results/final/step1b.csv). Step 2: vF / vF-img frozen (results/final/frozen.json, code 68a0211, pushed 0374505) and scored on the location test (results/final/step2_loc_vf.csv). Step 3 datasets fixed (results/final/datasets.md: HIBA, MSKCC, PATCH16); label-free feature extraction running; no Step 3 score yet. Spend US$6.25 (cap US$25 since P1).

- 2026-12-16 23:15 UTC — A73 amendment 1 (author; pulled 22:20 UTC, before any Step 3 dataset was chosen or scored): Step 3 primary claim is image only, vF-img vs the papers' image-only probes on every Step 3 dataset (the Step 3 Holm family); vF (image + metadata) secondary, only on datasets with metadata (HIBA, MSKCC), only vs probe + M, own Holm family, labelled 'image + metadata vs probe + metadata'. Applied: vF-img frozen together with vF in results/final/frozen.json (pushed 0374505); results/final/datasets.md and scripts/replication/final/s3.py implement the two families. Step 1 was not stopped (1a and 1b scored). No Step 3 score exists yet.

- 2026-12-16 23:44 UTC — A73 amendment 2 (author; pulled before any Step 3 choice, gate or score): Dermnet added to Step 3 (author accepted the Kaggle terms on their own account; the machine accepted nothing and did not use Kaggle — PanDerm's archive file was downloaded from its public Drive link, so the author's token was not needed). Archive split: train 12,484 / val 3,073 / test 4,002 (>= 300, kept), 23 classes. Gate: PanDerm-L LP, W-F1 within 0.05 of 0.619 (Suppl. Data Table 11, p. 10). Primary vF-img vs that probe, W-F1, image-level bootstrap. Step 3 Holm family = HIBA, MSKCC, PATCH16, Dermnet. Archive quirk recorded in results/final/datasets.md (698 duplicated file names, 397 test rows share a file with a train/val row). Spend US$6.38.

- 2026-12-17 00:02 UTC — A73 amendment 3 (author; pulled before any Step 3 score; Step 3 unchanged): after Step 3, vF-img is scored once on every benchmark of Amendment 3 tables A and B. results/final/complete_untouched.md written and pushed before any such score: confirmatory = the four Step 3 datasets (MSKCC: 249 of 1,664 test images were earlier P16 / P6 trap-set test images, all outside the registered sensitivity subset); every other benchmark is reported. Pewton's real-DCA test needs 220 Fitzpatrick17k images from a Kaggle mirror (forbidden by the P1 rule; not on this machine): not run unless amended.

- 2026-12-17 00:09 UTC — A73 am. 3 implementation, fixed before any vF-img score on these benchmarks (scripts/replication/final/a3.py, a3feat.py). (i) α / C: per benchmark, on its own validation split, by its headline metric (the Step 3 rule). The T2 / T3 rows (DermLIP / DermFM-Zero splits) keep the frozen settings, since those were chosen on exactly these splits. (ii) LEACE uses the benchmark's own training artifact flags, eligible ones only (frozen rule): BCN20000 the ISIC 2019 artifact flags (as E1), CBDebug the trap-set labels (as P16 v7L), EPVT Bissoto's flags > 0.6 (as P6 v7L). HAM, PAD and the Step 3 sets ship no flags, so LEACE is a no-op there. (iii) Comparators reuse saved predictions where the split is identical: PanDerm HAM_clean (their-code run, p1_ham gate_out), BCN released (P26 lp), BCN re-splits (E1 R0, PanDerm probe refitted), T2 / T3 DermLIP and Open probes (results/v16 scores), CBDebug (P16, 15 runs), EPVT (P6, 5 seeds). PanDerm's PAD-UFES-20 archive (pad-ufes.zip, file 2000.csv) has a split identical to T3 (2,298 rows, every split label equal, image bytes equal in a 40-image check); their probe is run once with linear_eval.py. (iv) Bootstrap: lesion / patient clusters where ids exist; crossed seed × image for CBDebug / EPVT, as before. (v) EPVT trap sets: Bissoto artifact-generalization-skin @ 54b20fb (public GitHub). 2,071 of its 20,599 images are ISIC 2019 '_downsampled' files. Native images throughout. Pewton: not run (Fitzpatrick17k mirror; see complete_untouched.md). Spend US$6.46 at 00:09.

- 2026-12-17 08:17 UTC — Step 3 extraction complete. All four datasets were checked: rows, key order and finite features (HIBA 1,635; MSKCC 8,984; PATCH16 40,393; Dermnet 19,559). results/final/step3_choices.json was chosen on the validation rows only (headline metric) and pushed BEFORE any gate or score:
  - vF-img: HIBA α 0.5 C 0.3; MSKCC α 1 C 3; PATCH16 α 1 C 30 (the top of the frozen grid, reported as such); Dermnet α 1 C 3.
  - vF: HIBA α 0.5 C 0.3; MSKCC α 1 C 3.
  - PanDerm-L + M: HIBA C 10, MSKCC C 3. Open + M: HIBA C 1, MSKCC C 3.
  Engineering fix only: allow_pickle=True when loading the feature files, whose keys are stored as objects (s3.py, a3.py). Amendment 3 features: a mask-lookup bug in a3feat.py for the native CBDebug set was fixed and that step rerun. No vF / vF-img score exists on any Step 3 or Amendment 3 benchmark. Spend US$7.98.

- 2026-12-17 08:27 UTC — Step 3 gate runs 08:20–08:26 all crashed while loading images, before any prediction: the root path lost its trailing '/' (Path() drops it), so PanDerm's Derm_Dataset could not open any image (log: 'Error opening file: .../imagesISIC_….JPG'). No gate value, prediction or vF / vF-img score was produced. Fix: root + '/'. The four one-time markers results/final/scored/<ds>_gate.started were removed (they had marked crashed runs), and the gates were rerun unchanged otherwise.

- 2026-12-17 09:44 UTC — A73 amendments 4 and 5 (author), pulled when the Step 3 gates for HIBA, MSKCC and Dermnet had run and PATCH16's was running. No Step 3 test score of vF-img, vF or any model of ours existed: step3.started was never created and no vF-img / vF Step 3 prediction was made.
  Gate values seen, all passed: HIBA AUROC 0.949 (published 0.948); MSKCC 0.758 (0.761); Dermnet W-F1 0.620 (0.619).
  The Open official probe (record only): HIBA 0.993, MSKCC 0.936, Dermnet 0.860.
  Applied: DermFM-Zero is removed from the method and every comparison. vF-img and vF are NOT scored in Step 3; their frozen settings and step3_choices.json stay as a record. The single model is vF-img-PD: PanDerm-L only. Whole image = layers 15 / 18 / 21 of 24 (mean patch token, pre-norm, as v17) + the final pooled LP feature (forward_features, as linear_eval.py), each averaged over 8 dihedral views. Lesion block = PanDerm-L masked + ring (D4), no DermLIP. Same within-class LEACE, head, grid and tie rule; α / C on each dataset's validation split. Step 3 primary = vF-img-PD vs the PanDerm-L probe (gate predictions), Holm over four, MSKCC also without the 249 earlier-used images. Amendment 3 tables A and B are rerun for vF-img-PD; DermFM-Zero-Open rows dropped; Open gate runs kept as a record. Queued lesion-block runs now extract only PanDerm-L views (DermLIP views no longer used). Spend US$8.25.

- 2026-12-17 10:16 UTC — All four Step 3 gates passed: HIBA 0.949, MSKCC 0.758, Dermnet 0.620, PATCH16 W-F1 0.901 (published 0.903). The DermFM-Zero-Open official probe on PATCH16 (record only; DermFM-Zero removed by am. 5) was stopped unfinished to free the GPU for vF-img-PD. Open gate runs for HIBA, MSKCC and Dermnet stay as records. PATCH16_panderm_test.csv was written from their saved predictions as s3.gate does; its W-F1 equals the gate value.

- 2026-12-17 10:52 UTC — A73 amendment 6 (author), pulled at 30325a2. No vF-img-PD choice, score marker or score existed: results/final/step3_pd* absent, results/final/scored/ held only the four gate markers. Item 1 applied before the choices: the Step 3 verdict is the Bonferroni-adjusted percentile interval above 0, with no change to the computation. vfpd.finalize() adds the ordinary 95 % interval, raw p (text '< 1e-4' when no draw ≤ 0), Holm p, tail counts and usable draws (non-finite draws excluded and counted). Columns are renamed lo/hi_bonferroni_adj in vfpd.py and a3.py, and the datasets.md wording is fixed (old rule struck through). Unit test tests/test_step3_rule.py (5 tests, including one where Holm says yes and the Bonferroni interval says no) passes. Items 2 (grouped PAD folds) and 3 (E2 interaction, exploratory) are queued after Step 3 and table A.

- 2026-12-17 10:55 UTC — A73 am. 6 items 2 and 3 code. Item 3 (EXPLORATORY; from saved E2 scores, no new fits): results/final/e2_interaction.csv (scripts/replication/final/e2inter.py). Interaction (outside gain − inside gain over R0, reversed AUROC, BCN lesion-disjoint folds, one FoldBoot, 10,000, seed 20261215): R2 (masking alone) +0.303 [0.270, 0.342] (gain outside +0.335, inside +0.031); R7_df (v7L) −0.086 [−0.101, −0.069] (outside +0.284, inside +0.369). vF-img-PD is added once a3.loc_bcn has run (it saves its scores). Item 2: padgroup.py; folds verified label-free (2,298 images, 1,373 patients, sha1 9cc2d81c00abdcb0ba3b222ba397b18bcc610cc9, zero shared patients, 32 byte-identical images = 16 pairs). Competitor fold runs (PanDerm-L, both DermLIP) are queued after the Step 3 PanDerm-L features. vF-img-PD is scored after Step 3 and table A. Spend US$8.47.

- 2026-12-17 12:48 UTC — vF-img-PD Step 3 choices (validation split only, headline metric, frozen grid and tie rule; no score computed): HIBA α 1 / C 0.3; MSKCC 1 / 10; PATCH16 1 / 30; Dermnet 0.5 / 30. No dataset ships flags, so LEACE erases nothing. Written to results/final/step3_pd_choices.json and pushed before any vF-img-PD score. Spend US$8.82.

- 2026-12-17 12:50 UTC — A73 STEP 3 SCORED ONCE (vF-img-PD vs the PanDerm-L probe, their code, gate predictions; one family k = 4; verdict = Bonferroni-adjusted interval above 0, A73 am. 6). PATCH16 W-F1 0.9116 vs 0.9014, Δ +0.0102, Bonferroni [+0.0027, +0.0239] → BEATEN. Dermnet W-F1 0.6749 vs 0.6196, Δ +0.0553 [+0.0387, +0.0716] → BEATEN. HIBA AUROC 0.9523 vs 0.9492, Δ +0.0032 [−0.0180, +0.0252] → not beaten. MSKCC AUROC 0.7531 vs 0.7583, Δ −0.0052 [−0.0565, +0.0393] → not beaten. Reported: MSKCC without the 249 earlier-used images Δ −0.0093 [95 %: −0.0524, +0.0291]; MSKCC not in ISIC2018 T1/2 or ISIC2019 Δ −0.0147; Dermnet unique file names Δ +0.0608 [+0.0470, +0.0743]. The whole-benchmark claim (all four) is NOT met; the paper names PATCH16 and Dermnet as won and reports all four. Files: results/final/step3_pd.csv, step3_pd_scores.csv.gz. Next: Amendment 3 tables A and B for vF-img-PD, then am. 6 item 2 (grouped PAD).

- 2026-12-17 13:09 UTC — A3 table A, first rows (vF-img-PD, reported): DermLIP HAM split acc 0.917 vs DermLIP_ViT 0.851 (+0.066 [0.049, 0.083]) and vs DermLIP_PanDerm 0.884 (+0.033 [0.017, 0.049]). DermLIP PAD split 0.774 vs 0.761 (+0.013, CI spans 0) and vs 0.740 (+0.035 [−0.002, 0.072]). PanDerm HAM_clean W-F1 0.939 vs the PanDerm-L probe 0.923 (+0.016 [0.005, 0.028]). PanDerm PAD archive W-F1 0.770 vs 0.757 (+0.013 [−0.015, 0.041]).

- 2026-12-17 13:35 UTC — A3 table B, PAD location (E5) rows for vF-img-PD (reported). Reversed-test AUROC: disc inside the lesion 0.761 vs PanDerm-L 0.542 (+0.219 [0.170, 0.270]), vs DermLIP ViT 0.456 (+0.305), vs DermLIP PanDerm 0.507 (+0.254); disc outside 0.778 vs 0.572 (+0.206 [0.157, 0.256]), vs 0.600 (+0.178), vs 0.592 (+0.186). Clean test: within ±0.015 of PanDerm-L and DermLIP ViT (CIs span 0); +0.048 vs DermLIP PanDerm. am. 6 item 2 competitor fold runs done (PanDerm-L and both DermLIP, 5 folds). Spend US$8.96.

- 2026-12-17 13:43 UTC — A73 amendment 7 (author; pulled at 49f743e): component ablation of vF-img-PD, arms A0–A6, all rows reported, no verdicts. Code: scripts/replication/final/ablate.py. It uses cached PanDerm-L features only and runs on CPU beside the A3 chain. A4 is asserted to reproduce the a3 / Step 3 vF-img-PD values. On Step 3, A4 = A3 at the same α / C is asserted. Running now: PAD E5 and the four Step 3 datasets. BCN E2 follows once a3.loc_bcn has run. CANNOT BE DONE AS WRITTEN, reported to the author: A0 (a PanDerm-L probe refitted on the disc data) does not exist for the CBDebug E3 or HAM10000 location tests. Those location runs had only CBDebug / P16 methods and the DermLIP probes, and am. 7 forbids new extraction. So A2−A0, A1−A0 and both location interactions cannot be computed there. Waiting for the author's decision; the A0-free arms and contrasts are not run there until then.

- 2026-12-17 13:48 UTC — A73 am. 7, PAD E5 ablation done (reported). A4 reproduced the a3 vF-img-PD values exactly. Reversed AUROC inside / outside: A0 0.542 / 0.572; A1 masking 0.424 / 0.855; A2 0.560 / 0.617; A3 0.555 / 0.622; A4 0.761 / 0.778; A5 0.766 / 0.775; A6 0.731 / 0.808. Erasure A4−A3 +0.206 [0.169, 0.245] inside, +0.156 [0.126, 0.188] outside. Lesion views A3−A2 ≈ 0. Interaction (A1−A0) out−in +0.401 [0.341, 0.463]; (A4−A0) out−in −0.013 [−0.034, 0.008]. Clean AUROC: A4−A3 −0.006 / −0.002 (CIs span 0).

- 2026-12-17 14:06 UTC — A73 am. 7, Step 3 ablation done (reported). On all four datasets A4 = A3 at the same α / C, and the A3 grid chose the same α / C (LEACE inactive, no flags). Headline metric A0 / A2 / A3 = A4: HIBA 0.949 / 0.951 / 0.952; MSKCC 0.758 / 0.753 / 0.753; PATCH16 0.901 / 0.911 / 0.912; Dermnet 0.620 / 0.666 / 0.675. Layers + head (A2−A0): Dermnet +0.047 [0.034, 0.059], PATCH16 +0.009 [0.003, 0.018], HIBA / MSKCC CIs span 0. Lesion views (A3−A2): Dermnet +0.009 [0.002, 0.015], others ≈ 0.
- 2026-12-17 14:06 UTC — A73 am. 3 BCN20000 (PanDerm) and CBDebug rows scored (exit 0). **a3 loc_cbdebug FAILED (exit 1) before any score was computed:** after the fits, the comparison found CBDebug's saved location runs (results/replication/cbdebug/location, from the original P16 machine) on a different image set. Their summary: 2,508 disc-feasible images, split-1 test n = 581. The P16 location data on this machine (/workspace/data/p16_cbdebug, rebuilt 2026-12-15, masks224.npy regenerated): 2,480 feasible, split-1 test n = 565. The disc placements depend on the masks, so the split / data are NOT identical, and am. 3's reuse rule does not allow pairing them. STOPPED for this row and reported to the author. Marker a3_loc_cbdebug.started left in place, no score seen. Options: (a) rerun P16's CBDebug location pipeline (location.py run, 15 runs) on the rebuilt data; (b) report the row as not run. The am. 7 / 8 CBDebug location ablation (A0–A6, all on the rebuilt data) is unaffected except for its A4 = a3-row check, and is held with this row.
- 2026-12-17 14:06 UTC — A71 am. 3 and A73 am. 9 (author; pulled at e64636b). Paused P1 E9 R-arm runs (pids 11068 budget1, 12717 budget2; no output written) were stopped, as E9 R-arm runs are dropped. New code: final/effeat.py (identity and horizontal-flip W / L features; the D4 mean is checked against the stored 8-view features before saving; cost timing), final/effic.py (variants Full, P1–P5, the registered recommendation rule), final/p1pd.py (E8 MONET flags, E9 label budget / calibration / cost on vF-img-PD). Queued in /workspace/orch/after.sh behind the A3 chain and the am. 7 / 8 ablation. GPU extraction runs strictly one job at a time: MONET scores, then the W / L single-view features (PAD, BCN, Step 3), then the cost timing alone. Head fits (BlockProbe, float64 on the GPU, light) run in two lanes beside it, as the chain's fits did beside extraction.

- 2026-12-17 14:10 UTC — A73 amendment 10 (author; pulled at 4a73409): rerun P16's CBDebug location pipeline on the rebuilt data. **Cannot be done as written yet; STOPPED and reported.** location.py run needs four files under /workspace/data/p16_cbdebug that are not on this machine: biomedclip.npz (cbdebug.py embed), concepts/texture224.npz, a_biomedclip_masked.npy and dino518.npz (arms.py feats), plus location.py embed. Three can be rebuilt with P16's committed, unchanged code. BioMedCLIP is public on the HF hub (not cached here, needs a download); DINO is cached in /workspace/data/torch_hub. But **concepts/texture224.npz (DISC's 53 texture-concept images for the CBDebug Mixup step) has no committed builder.** P16 built it on its machine from DISC's released Stable-Diffusion concept bank (public Drive folder 1EX0MP39xvUaYprCIReuTQWVZPj7xsops, third_party/disc/SOURCE.md); the number of images per concept and the resize rule are not recorded. Proposed rule for the author: every image of each texture concept in the released bank, resized to 224 × 224 (PIL bilinear, as images224.npz). The concept names would be checked against P16's recorded names (results/replication/cbdebug/feedback_flags.json). Nothing run, nothing scored; waiting for the author.

- 2026-12-17 14:15 UTC — A73 amendment 11 (author; pulled at 6dd5773). Code: scripts/replication/final/cbdrerun.py. P16's p16_cbdebug code is unchanged; only its output directory is set, to results/final/cbdebug_rerun/{original,location}, so P16's record stays untouched. P16's 53 texture names are recovered in full: the 61 concept names in feedback_flags.json minus cbdebug.ISIC_CONCEPTS (8) = 53. DISC's texture concept release (Drive 1EX0MP39xvUaYprCIReuTQWVZPj7xsops) is a single archive, downloading to /workspace/data/p16_cbdebug/disc_src (outside the repo). The bank's SHA-256 and per-concept counts go to results/final/cbdebug_rerun/bank.json and will be copied here. Gates in order: name check → BioMedCLIP embed → bank check (CBDebug mean test AUROC within 0.05 of P16's 0.498) → arms.feats + location embed / run → a3 loc_cbdebug (marker removed; no score had been seen) → ablate cbd. If either check fails, the row is 'not run (concept bank could not be rebuilt faithfully)'. a3.loc_cbdebug now reads the am. 10 rerun scores, before any score of that row. Queued first in the GPU lane of /workspace/orch/after.sh (restarted; it was still waiting and had run nothing), behind the A3 chain and ablate2.

- 2026-12-17 14:19 UTC — A73 amendment 12 (author; pulled at 614217f). Code: scripts/replication/final/abl12.py, cached features only. Items: (1) difference of interactions, one FoldBoot over both positions and both arms. A1 / A4 come from the am. 7 fits, re-derived deterministically at their recorded α / C (all arm values are asserted equal to the saved ablation rows); A0 = the saved probe predictions. (2) A3 at A4's α / C, A4 at A3's, A5 at A2's, with A4−A3 and A5−A2 beside the tuned contrasts. (3) Noisy flags (p 0.1 / 0.2 / 0.3, seeds 0–2; rng = [seed, 100p, fold]) and predicted flags: logistic regression (sklearn defaults, standardised) on W = [15, 18, 21, G] concatenated, a random 10 % of training images labelled (rng = [seed, fold]), threshold 0.5, accuracy on the other 90 %; α / C by the validation rule each time. The E9 label budget is unchanged. PAD running now (/workspace/orch/am12.sh, 2 threads, light). BCN follows automatically once 'ablate bcn' has run. ablate.table() excludes the *_am12 files.

- 2026-12-17 14:21 UTC — A73 am. 11 bank rebuilt and NAME CHECK PASSED. The DISC texture release (zip, 6,027,532,831 bytes, layout texture/<concept>/positives/*.png, archive SHA-256 7d69078504702f69b07024ee5d73804a282e880563058eabd4bed9bcaa9c9f59) holds exactly 53 concept folders, and they equal P16's 53 texture names (none missing, no duplicates). Bank: /workspace/data/p16_cbdebug/concepts/texture224.npz, SHA-256 5545965c594d3d7066b32a8a844a8df64f809491fb6f553f25d92ca7afcf2863, 200 images per concept for all 53 concepts (10,600 in total). PIL bilinear 224 × 224, RGB, sorted file names. Record: results/final/cbdebug_rerun/bank.json. Next (GPU lane, after the A3 chain): BioMedCLIP embed, then the bank check (CBDebug original task, 15 runs, within 0.05 of 0.498). The lane will rebuild the bank deterministically from the same archive; its hash is re-checked.

- 2026-12-17 14:30 UTC — Scheduling change (author; no registration change). Overnight GPU queue order is now: CBDebug rerun (am. 10 / 11) → am. 9 single-view W / L extraction (PAD, BCN, Step 3) → efficiency rows (effic.py pad / bcn / step3, then the new 'perf' step writing results/final/efficiency.csv) → E8 MONET scores → cost timing last. The timing runs alone: it waits until the fit lanes (E9 budget, E8 fits) and am. 12 have finished. The efficiency cost columns and the recommendation (effic.py table) follow the timing. /workspace/orch/after.sh was rewritten and restarted while still waiting (nothing had run). Everything else unchanged.

- 2026-12-17 14:40 UTC — Scheduling (author; no registration change): the BCN label-budget job with the disc outside the lesion now runs in lane A, after the disc-inside job, instead of at the end of lane B. after.sh was restarted while still waiting (nothing had run). Also planned: once the A3 chain, the patient-separated PAD folds (padgroup score) and the CBDebug location row (or its 'not run' status) are done, an INTERIM results/final/complete_table.csv and docs/VF_IMG_RESULTS.md (marked interim) are pushed. Both are regenerated as final at the end.

- 2026-12-17 15:11 UTC — A3 rows scored (reported): CBDebug trap sets AUROC 0.688 vs CBDebug 0.498 (+0.191 [0.119, 0.264]; published 0.580). EPVT bias 1: 0.743 vs 0.696 (+0.047 [0.033, 0.060]; published 0.746). EPVT bias 0.9: 0.804 vs 0.775 (+0.029 [0.012, 0.045]; published 0.786). HAM location reversed AUROC, disc inside: 0.811 vs DermLIP ViT 0.541 / DermLIP PanDerm 0.614; disc outside: 0.857 vs 0.849 / 0.844. Am. 12 PAD: difference of interactions +0.414 [0.357, 0.473]. Matched settings: erasure stays large, A4−A3 at A4's α / C +0.169 inside / +0.150 outside; at A3's +0.277 / +0.205. Noisy flags cost 0.13–0.20 reversed AUROC even at 10 % flips. Predicted flags (detector accuracy 0.98–0.99 on held-out training images) cost 0.01–0.02. Spend US$9.26.

- 2026-12-17 15:45 UTC — A3 table B: BCN20000 E2 location rows (vF-img-PD vs the PanDerm-L probe R0, lesion FoldBoot, reported). Reversed AUROC: disc inside 0.759 vs 0.387 (+0.372 [0.344, 0.402]); disc outside 0.791 vs 0.521 (+0.270 [0.242, 0.303]). Clean AUROC: inside 0.850 vs 0.849 (+0.000 [−0.019, 0.022]); outside 0.861 vs 0.844 (+0.016 [−0.001, 0.035]). Am. 6 item 3 (exploratory): e2_interaction.csv regenerated with vF-img-PD added from the saved a3.loc_bcn scores.

- 2026-12-17 16:29 UTC — A3 CHAIN DONE (16:28). Table B, the DermLIP probes with their own code on the Step 3 splits (reported; vF-img-PD values are its Step 3 values). HIBA AUROC: vF-img-PD 0.952 vs DermLIP ViT 0.950 (+0.002 [−0.019, 0.023]) and vs DermLIP PanDerm 0.986 (−0.034 [−0.057, −0.015]). MSKCC: 0.753 vs 0.847 (−0.094) and 0.959 (−0.206). Dermnet W-F1: 0.675 vs 0.679 (−0.004 [−0.019, 0.010]) and 0.925 (−0.250). The DermLIP_PanDerm-B gaps resemble the DermFM-Zero-Open gaps that prompted am. 4 / 5. Derm1M (DermLIP's pretraining data) may contain these sources; not checked, flagged to the author, no action taken. Note: the label text in these rows says 'vF-img'; it means vF-img-PD (wording fixed when the table is built).

- 2026-12-17 16:46 UTC — A73 amendment 13 + addendum (author; labelling and placement only; nothing rerun, no row dropped). **Order:** this labelling was decided after the DermLIP new-dataset rows (HIBA / MSKCC / Dermnet) had been scored and seen. The placement rule was fixed by the author before the source check was read. Check done (results/final/pretraining_sources.md, new DermLIP section, with quotes and page numbers): Derm1M paper (arXiv 2503.14911), README (92d8fa9), the HF dataset card (card only; data not downloaded, licence not accepted) and both DermLIP model cards. Derm1M lists exactly two public datasets, 'SCIN [37] and MSKCC [6]' (p. 3), with MSKCC giving 10,619 pairs (p. 14–15). The image encoders start from PanDerm-B (DermLIP PanDerm-B) and OpenAI CLIP (DermLIP ViT-B/16). Result: **MSKCC: encoder may have seen these images** (both DermLIP models; 2 rows). HIBA, Dermnet (named in Derm1M only as a comparison dataset), HAM10000 and PAD-UFES-20, including the HAM and PAD location tests and the patient-separated PAD folds: **no listed overlap** (24 rows now, plus the PAD-fold rows when scored). Not checkable: per-image sources of forums / YouTube / PubMed / teaching material. a3.table() adds a 'source_label' column. VF_IMG_RESULTS.md: labelled rows go to a supplementary table, excluded from the conclusions, stated as not informative about superiority either way. Other DermLIP rows stay where Amendment 3 puts them; the rule applies identically whichever side a row favours.

- 2026-12-17 17:01 UTC — A73 amendment 14 (author; EXPLORATORY: every row labelled 'exploratory', no verdict; designed after the DermLIP new-dataset rows were seen). Code: scripts/replication/final/dlsame.py. vF-img-DL = vF-img-PD with DermLIP PanDerm-B's image encoder only. Weights: redlessone/DermLIP_PanDerm-base-w-PubMed-256, loaded with Derm1M's get_encoder and its own transform (Resize 256, CenterCrop 224, ImageNet normalisation). Whole-image block: mean patch token after blocks 8 / 9 / 11 of 12 (round-half-up of l × 12 / 24), plus encode_image (768-d, the feature their linear probe uses), each the mean over the 8 dihedral views. The extractor checks that view 0's embedding equals the probe feature. Lesion block: the existing v8 'dl' masked + ring features (8 views, 1536-d each, made by s3prep.L earlier; checked to cover all 1,635 / 8,984 / 19,559 images). LEACE: no eligible flags on HIBA / MSKCC / Dermnet, so inactive (recorded in dlsame_choices.json). Grid, tie rule and head unchanged. Queue (after.sh lane G): after CBD_DONE and before the efficiency extraction, whole-image features for HIBA, MSKCC, Dermnet. Then, off the GPU lane: choose → dlsame_choices.json pushed → only after a successful push, score once (marker a3_dlsame). Output: complete_rows/dermlip_sameenc.csv (method column vF-img-DL). Comparators: the DermLIP PanDerm-B probe (saved a3.newds_run predictions) and vF-img-PD (saved Step 3 predictions). Step 3 bootstrap: patient for HIBA / MSKCC, image for Dermnet; 10,000 draws, seed 20261215. MSKCC rows carry 'encoder may have seen these images' and go to the supplementary table only (am. 13). a3.table() keeps a row's own source_label. The cost timing now also waits for DLSAME_DONE. after.sh restarted while still waiting (nothing had run).

- 2026-12-17 17:13 UTC — Engineering fix before A73 am. 14 runs (author-requested; no registration change; no vF-img-DL output existed: /workspace/data/final/dl/ empty, no choices file, no score). In dlsame.py, the first-batch identity check (encode_image(x)) re-fired the block hooks after the 8-view pass, replacing cap[l] (8B rows) with B rows before the stack. The stack would most likely have raised a shape error on batch 0 rather than writing wrong values, but it was a bug either way. Fix: per-batch code moved to _batch(). It copies the hook captures right after the 8-view pass, asserts on every batch that each capture and g have exactly 8 × batch rows, and only then runs the identity check. New 'python dlsame.py smoke' (CPU, 4 HIBA images): batch 1 with the check, batch 2 without, each against a reference that reads the captures immediately after each single-view forward. Max relative difference 0.00e+00 for both: DLSAME_SMOKE_OK. pdfeat.py and effeat.py are unaffected. pdfeat stacks the captures right after its single 8-view forward. effeat W()'s feats() runs one forward and stacks at once (its first-batch check calls feats() per view), and its cost() reads the captures right after each forward. Neither runs a hook-firing pass between capture and stack.

- 2026-12-17 17:21 UTC — Am. 6 item 2: vF-img-PD on the patient-separated PAD folds (5 folds, 2,298 images; reported; DermLIP rows: no listed overlap, am. 13). Accuracy 0.759 vs PanDerm-L probe 0.734 (+0.025 [0.012, 0.039]), DermLIP ViT 0.743 (+0.017 [0.000, 0.033]), DermLIP PanDerm-B 0.721 (+0.038 [0.019, 0.057]). W-F1 0.743 vs 0.729 / 0.733 / 0.717 (+0.014 [−0.000, 0.027] / +0.010 / +0.026 [0.007, 0.045]). Balanced accuracy 0.636 vs 0.645 / 0.643 / 0.637 (all intervals include 0). The same holds without the 32 byte-identical images. Am. 7 BCN E2 ablation (reversed AUROC, inside / outside): A0 0.387 / 0.521; A1 0.450 / 0.852; A2 0.482 / 0.588; A3 0.484 / 0.593; A4 0.759 / 0.791; A5 0.763 / 0.791; A6 0.756 / 0.804. A4−A3 +0.275 / +0.198. Interaction: A1 +0.268 [0.236, 0.305], A4 −0.101 [−0.115, −0.087]. Am. 12 BCN started 16:58. Scheduling stall (engineering): ablate2.sh's wait 'while pgrep -f "ablate.py a0_prep"' matched its own still-open launcher shell, whose command line contained that text. So A0 (am. 8) waited from 16:28 instead of starting. a0_prep had finished (24 CSVs checked). Stopped that launcher shell (pid 128332) at 17:25; ablate2.sh carried on, and a0_run started 17:26. Delay ≈ 55 min, nothing lost. Spend US$9.7.

- 2026-12-17 17:32 UTC — **Correction** (engineering; no registration change). padgroup.py hard-coded an alphabetical PAD class list, but the E7 / LP labels are NEV, BCC, ACK, SEK, SCC, MEL. So in the first push (08dda8a) the per-class recall / support columns of padgroup_vfimgpd_metrics.csv had wrong names: 'ACK', 'MEL', 'NEV' and 'SEK' were really NEV, ACK, SEK and MEL; BCC and SCC were right by coincidence. Overall metrics and all comparisons were unaffected. Fix: pad_classes() derives the map by joining the E7 ids with metadata.csv 'diagnostic', asserting a one-to-one map, metadata counts and the expected order. 'padgroup.py fix_metrics' rebuilt the per-class columns from the saved predictions only: no refit, no rescore, markers untouched. Accuracy, W-F1, macro-F1 and padgroup_vfimgpd.csv were asserted identical. Corrected recall, vF-img-PD vs PanDerm-L / DermLIP ViT / DermLIP PanDerm-B probes: MEL 0.462 vs 0.558 / 0.500 / 0.577; SCC 0.146 vs 0.245 / 0.224 / 0.271; BCC 0.859 vs 0.807 / 0.820 / 0.780; ACK 0.823 vs 0.790 / 0.797 / 0.795; NEV 0.791 vs 0.754 / 0.746 / 0.746; SEK 0.736 vs 0.715 / 0.770 / 0.655. vF-img-PD is lower than every probe on SCC and melanoma. Audit of every other PAD report (results/final/pad_label_audit.md): no other report affected. V19_RESULTS per-class table: correct order, values checked. P27 own_*: self-consistent alphabetical encoding. v20 SCC error analysis: re-checked from saved predictions, consistent. v-series context CSVs: integer indices. A73 Step 1a / 1b, Amendment 3, E5 / location, ablation: no per-class output. VF_IMG_RESULTS.md (not yet written) will carry the correction note in its PAD section.

- 2026-12-17 17:58 UTC — A73 amendment 15 + addenda 1–2 (author). Data prep done before anything is run or scored (details in results/final/datasets.md, Derm7pt section, pushed now).
  - **Kaggle download:** menakamohanakumar/derm7pt, author's token, nothing accepted by the machine. ~/.kaggle/kaggle.json is absent here, so the author's token from /workspace/.env (KAGGLE_API_TOKEN) was used without writing it anywhere — **flagged for the author**.
  - **Split:** PanDerm's archive CSVs only, read with range requests; no archive images downloaded.
  - **Integrity:** all checks passed (1,011 cases; 2,013 images all decode; every split name present; no duplicates; no case in two splits).
  - **Tasks with a PanDerm LP value:** only Derm7pt c (clinical, melanoma). Gate AUROC 0.876, Suppl. Data Table 4, p. 3 (also accuracy 84.94, Suppl. Data Table 2, p. 2). DermD appears only in Fig. 2c external validation with no numeric value, so it is not a task (flagged).
  - **Queue:** GPU work is queued after the current GPU jobs and the am. 14 features, before the efficiency extraction; nothing running is interrupted.

- 2026-12-17 18:00 UTC — A73 am. 15: code scripts/replication/final/d7.py; queued in after.sh lane G after the am. 14 features and before the efficiency extraction (nothing running was interrupted).
  - **prep (done):** /workspace/data/final/step3/Derm7ptC = PanDerm's atlas-clinical-all.csv unchanged, plus a symlink per file name to the Kaggle image. Table: 837 rows, train / val / test 544 / 125 / 168, melanoma 148 / 41 / 57, cluster = case.
  - **GPU, in order:**
    1. U-Net masks (empty-mask fallback count logged and reported).
    2. PanDerm-L lesion views (s3prep.L).
    3. PanDerm-L W (pdfeat).
    4. Gate: their linear_eval.py on the CSV as shipped, AUROC within 0.05 of 0.876; one-time marker.
    5. valrun: their code again, same training rows, test = val + test, to get the probe's validation probabilities. Asserted equal to the gate on the test rows.
    6. pad_val: the same for the three PAD fold probes (PanDerm-L, both DermLIP). Their test-fold part is asserted equal to the saved predictions.
  - **Then, off the GPU lane:**
    - choose: vF-img-PD α / C on val AUROC; τ for vF-img-PD-LA and PanDerm-L-probe-LA, each on its own validation probabilities. LEACE is inactive (no flags). d7_gate.json + d7_choices.json are pushed, and only after that push comes the one-time score (Families 1 and 2, per-class recall / precision, confusion matrices, τ).
    - pad_star: the τ rule per fold on validation folds, using vF-img-PD refits at the recorded α / C, asserted equal to the saved test predictions. Rows marked '*', with class names from padgroup.pad_classes().
  - **Why the extra probe runs:** the τ rule needs each comparator's validation probabilities, which the saved runs did not keep (their code writes test predictions only). The reruns are the same code on the same training rows; the assertions on the test parts show the models are identical.
  - The cost timing also waits for D7_DONE and PADSTAR_DONE.

- 2026-12-17 19:09 UTC — Am. 8 A0 runs done (18:11); am. 7 HAM location ablation and ablation.csv / ablation_interaction.csv written (18:23); ABLATE2_DONE. HAM reversed AUROC, inside / outside: A0 0.476 / 0.757; A1 0.649 / 0.718; A2 0.640 / 0.856; A3 0.658 / 0.762; A4 0.811 / 0.857; A5 0.804 / 0.903; A6 0.809 / 0.881. A4−A3 +0.153 / +0.096. Interaction A1 −0.212 [−0.233, −0.191], A4 −0.235 [−0.258, −0.212]: on HAM, masking alone also gains more with the disc inside, unlike PAD / BCN. The CBDebug A0 rows feed 'ablate cbd' after the am. 10 rerun. GPU lane: cbd bank kept (hash re-checked), BiomedCLIP embed done, bank check (15 runs) in progress. E9 calibration (Brier / ECE15) and the PAD label budget done (lane A). vF-img-PD has lower Brier than the PanDerm-L probe in every location setting and on Dermnet; on HIBA it is about level (0.061 vs 0.058; ECE 0.059 vs 0.028). Spend US$10.0.

- 2026-12-17 19:56 UTC — **A73 am. 11 bank check PASSED** (19:52). CBDebug original trap-set task with the rebuilt texture bank, 15 runs: mean test AUROC **0.5396** vs P16's 0.4976 (diff +0.042, tolerance 0.05). Other methods on the rebuilt bank vs P16: Original 0.407 vs 0.408; Remove 0.442; Retrain 0.401; Reweight 0.533 (results/final/cbdebug_rerun/bank_check.json; per-run files in cbdebug_rerun/original/). Both am. 11 checks have passed, so the am. 10 rerun goes ahead: features → P16 location.py on the rebuilt data → the held vF-img-PD CBDebug location row → 'ablate cbd'.
- 2026-12-17 19:56 UTC — Scheduling (author: 'start the remaining GPU queue now if this won't slow anything'; no registration change). GPU was ~26 % busy with light fits. after.sh was replaced by /workspace/orch/after2.sh; the old queue's bash processes were stopped while its running python jobs (cbd feats, budget_bcn inside) were left running and are waited for by pid. Two GPU chains now:
  - **G1 (CBDebug):** feats → loc → a3 loc_cbdebug2 → ablate cbd / table2 → CBD_DONE.
  - **G2 (everything else, same registered order, CPU niceness 10 so G1 keeps CPU priority):** am. 14 features → am. 15 Derm7pt GPU steps and PAD validation reruns → am. 9 single-view features → MONET scores.
  - The fit lanes and the push-before-score steps are unchanged. The cost timing still runs last and alone: it waits for every chain and lane to finish.
  - While G1 and G2 overlap (~1 h), each runs somewhat slower than alone; the total finish moves ~1.5 h earlier. No step's inputs, settings or outputs change.

- 2026-12-17 20:56 UTC — **A73 am. 15, Derm7pt c, scored once** (gate result and choices pushed 20:44 before the score).
  - **Masks:** shared U-Net; 4 / 837 empty masks fell back to full frame (0.5 %).
  - **Gate:** PanDerm-L probe with their code, AUROC **0.867** vs published 0.876, so **PASSED**. The valrun test part was identical to the gate (max |diff| 0).
  - **Choices:** vF-img-PD α 1, C 1 (val AUROC); τ = 1 for vF-img-PD-LA, τ = 0 for PanDerm-L-probe-LA.
  - **Family 1** (k = 1): AUROC 0.890 vs 0.867, +0.022, 95 % / Bonferroni [−0.010, 0.056] → **not beaten**.
  - **Family 2** (k = 2): vF-img-PD-LA vs probe-LA, accuracy 0.798 vs 0.833 (−0.036, adj. [−0.107, 0.036]); balanced accuracy 0.796 vs 0.793 (+0.003, adj. [−0.075, 0.083]) → **not beaten**.
  - **Melanoma recall / precision:** vF-img-PD 0.579 / 0.805; vF-img-PD-LA 0.789 / 0.672; probe and probe-LA 0.667 / 0.809. Confusion matrices: d7_confusion.json.
- 2026-12-17 20:56 UTC — **A73 am. 14 (EXPLORATORY) scored once** (choices pushed 20:41 before the score).
  - **vF-img-DL vs the DermLIP PanDerm-B probe:**
    - HIBA AUROC 0.989 vs 0.986 (+0.003 [−0.007, 0.012]).
    - Dermnet W-F1 0.883 vs 0.925 (−0.042 [−0.050, −0.034]).
    - MSKCC (supplementary only, am. 13) 0.947 vs 0.959 (−0.012 [−0.021, −0.003]).
  - **vF-img-DL vs vF-img-PD:** HIBA +0.036; Dermnet +0.208; MSKCC +0.194.
  - **Reading:** on DermLIP PanDerm-B's encoder the method does not add value over that encoder's own probe (level on HIBA, below on Dermnet); the encoder accounts for the large gaps. Exploratory, no verdict.
  - α / C: HIBA 0.5 / 3; MSKCC 1 / 3; Dermnet 0.5 / 10. LEACE inactive.
- Spend US$10.34.

- 2026-12-17 21:08 UTC — Location-test data-quality diagnostic (author request; no refit, no rescoring, no marker touched). Code: scripts/replication/final/locdiag.py (CPU only). Outputs: results/final/loc_disc_survival_summary.csv (+ per image loc_disc_survival.csv.gz) and loc_mask_consistency_ham.csv.gz.
  - **Disc survival, with exactly each pipeline's masks and placements:**
    - Masked view, disc OUTSIDE: 0 % of disc pixels visible in every image, for HAM (3,255 disc images), PAD (1,073) and BCN (7,257): mean = median = 0, share > 10 % = 0.
    - Masked view, disc INSIDE: 100 % visible everywhere.
    - Ring view, disc OUTSIDE: test mean visible 0.67 (HAM), 0.57 (PAD), 0.66 (BCN); share > 10 %: 0.77 / 0.67 / 0.76. The ring crop (1.3 × lesion box, ≥ 0.25 of the image) often contains an outside disc, by design.
  - **So the outside disc does NOT survive the mask on HAM.** HAM's A1 drop (reversed 0.718 vs clean 0.933) is not caused by disc pixels.
  - **Mask check:**
    - Placement mask and view mask are the same file at the same 224 grid in each pipeline: HAM hamloc/masks224.npz (official manual segmentations, resized 224 nearest); PAD P27 masks224.npy (shared U-Net); BCN p26 masks224.npz (shared U-Net). Each mask predates its placements.
    - **MISMATCH (HAM only):** in a3.loc_ham / ablate ham, the rows WITHOUT a disc take their lesion block from 'ham' = e6_v7.npy. E6 built it with the native-resolution manual segmentation (e6.masks, no 224 step). The rows WITH a disc take theirs from a3_hamloc_{pos}, built with the 224-resized copy (same segmentation, resized up again NEAREST at view time). The two masks differ at the boundary: IoU mean 0.990 (min 0.960), 0.21 % of image pixels on average. Images (decoded JPEG vs lossless PNG of the same pixels) and the feature pipeline (8-view D4 mean of the same pooling) otherwise match.
    - Because disc presence is correlated with the label in training and reversed at test, a systematic difference between disc and no-disc rows that is unrelated to the disc could act as a cue. That fits the observed pattern; it is not yet shown to be the cause.
    - PAD and BCN use one mask source for both kinds of rows: no mismatch.
  - **Scope (rows that depend on it):**
    - complete_rows/loc_ham.csv (vF-img-PD HAM location rows, 8 rows, table B).
    - Ablation HAM rows using the lesion block: A1, A3, A4, A6 and the contrasts / interactions involving them (ablation_rows/ham*.csv, ablation.csv, ablation_interaction.csv).
    - **Not affected:** A0 and both DermLIP probes (whole images, their code); A2 / A5 (no lesion block); PAD and BCN rows; E9 calibration (no HAM rows).
  - **Not fixed and not rerun:** reported to the author first, as instructed.

- 2026-12-17 21:17 UTC — **A73 amendment 16 (author, bug correction; HAM10000 location mask mismatch).** Order of events:
  1. 21:08: diagnostic found the mismatch, after the original HAM location rows (loc_ham.csv, ablation ham*.csv) had been scored and seen.
  2. Amendment 16 pulled (6673162).
  3. 21:13: the CBDebug chain (after2.sh G1) was held before its scoring step; cbdrerun loc (P16's own pipeline, comparator) kept running.
  - **Item 4, CBDebug consistency check** (ham16.py cbd → results/final/cbd_am16_check.json): **PASS**.
    - Rows without a disc (a3feat cbd224) and with a disc (cbdloc_*) use the same P16 masks224.npy arrays and the same 224×224 uint8 images (images224.npz vs disc_images.npz drawn on them).
    - The feature path is the same (v8feats.run masked + ring, pdfeat whole).
    - 300 images × 2 positions: raw images and masked / ring view inputs differ only inside the disc.
    - G1 tail relaunched as /workspace/orch/g1b.sh (same steps: a3 loc_cbdebug2 → ablate cbd → table → CBD_DONE), gated on that check.
  - **Items 1–2, HAM** (/workspace/orch/ham16.sh):
    1. Lossless PNGs of the same decoded images for all no-disc rows (all rows without a disc + all test rows, which form the clean test): 7,626 images.
    2. ham16.py check: sample of 350 disc images × 2 positions. Asserts clean PNG = decoded source, same masks224 arrays, and that the masked / ring view inputs differ only inside the disc. Stops on failure.
    3. a3feat L hamloc_clean (same v8feats path and masks224 as the disc rows).
    4. Score once: a3 loc_ham_am16 (8 rows → complete_rows/loc_ham_am16.csv) and ablate ham_am16 (A1, A3, A4, A6, contrasts, interactions → ablation_rows/ham_am16*.csv). Per-image probabilities are saved.
  - **Not rerun:** A0 (read from its saved probe outputs), DermLIP probes, A2, A5.
  - **Limitation (reported to the author):** A2 / A5 per-image probabilities were never saved, so the contrasts A3 − A2 ('lesion views') and A4 − A5 ('drop views') cannot be re-formed without refitting A2 / A5. They are left out of ham_am16 pending the author's decision.
  - The original rows stay as they are; the results documents will label them 'superseded: pipeline mismatch (Amendment 16)' and show both versions side by side. ablate.table() excludes *_am16 files from the main ablation concat (as *_am12).

- 2026-12-17 21:27 UTC — **A73 am. 15, PAD rows marked '*'** (d7 pad_val + pad_star, 21:24). For each patient fold, τ was chosen on that fold's own validation partition (per-fold reruns of the fits with test = val + test fold; test part asserted equal to the saved predictions). Pooled over 2,298 images:
  - vF-img-PD-LA: accuracy 0.752, BACC 0.681, SCC recall 0.255, MEL recall 0.654. Plain vF-img-PD: 0.759, 0.636, 0.146, 0.462.
  - PanDerm-L probe-LA: 0.719 / 0.652. DermLIP ViT-B-16 probe-LA: 0.737 / 0.645. DermLIP PanDerm-B probe-LA: 0.715 / 0.642.
  - τ for vF-img-PD-LA: 0.5 in folds 0–3, 0 in fold 4.
  - Without the 32 byte-identical images the pattern is the same.
  - Files: results/final/padgroup_la_star.csv, padgroup_la_star_tau.json.
- 2026-12-17 21:27 UTC — A73 amendment 17 (A7 / PAD-B2 / A8 extension) received. It works in a separate detached worktree (/workspace/wt_ext) and pushes only extension paths to this branch. The active queue is not touched.
- 2026-12-17 21:50 UTC — **A73 am. 17 engineering correction (author), before any real-data fit:**
  - Extension reference refits (A1–A6, and their use in A8 / transfer) run on the CPU in float64 with CUDA hidden, as do A7 and A7@A1.
  - A refit is accepted if every |ΔAUROC| vs published ≤ 0.005 (was 1e-6); otherwise it is unavailable.
  - Details: docs/extensions/a7_a8_pad/PROTOCOL.md §4 and STATUS; commit 705f0df.

- 2026-12-17 22:41 UTC — **Engineering fix (efficiency study, am. 9):**
  - Problem: effeat L for bcn and bcnloc_inside exited 1 (bcnloc_outside would too). armv3 prepends scripts/round8, whose own common.py shadowed v7l_p1/common.py (no attribute W). No feature or score had been produced.
  - Fix: effeat.lesion_src now imports v7l_p1/common explicitly and asserts it.
  - /workspace/orch/fixeff.sh re-extracts the three BCN lesion sets, reruns effic bcn (which will have found no features) and effic perf.
  - effeat cost now waits for EFF_BCN_FIX_DONE, so the cost timing stays alone. Nothing else changes.
- 2026-12-17 22:41 UTC — CBDebug: cbdrerun loc done (22:33); a3 loc_cbdebug2 is scoring (consistency check passed earlier).

- 2026-12-17 22:49 UTC — **A73 am. 16, engineering fix before any score:**
  - At 22:47, a3 loc_ham_am16 crashed while loading data, before any fit (KeyError).
  - Cause: the scoring code asked for the rebuilt no-disc lesion block for every HAM row. That block only covers rows used without a disc (7,626 images). Disc-present training / validation rows always take their disc block instead.
  - Fix: a3.ham_clean_blocks fills those unused entries with NaN and asserts that no NaN reaches a fit, in both a3.loc_ham(am16) and ablate.ham(am16).
  - The one-time marker written at 22:47:17 (no score computed) was moved aside to /workspace/data/final/a3_loc_ham_am16.started.crashed_2247, and the score was restarted (/workspace/orch/ham16b.sh).

- 2026-12-18 00:39 UTC — **Scheduling / engineering (author: 'do what you see right'):**
  - Problem: the CBDebug location score (a3 loc_cbdebug, am. 10) and the HAM am. 16 score were starved by CPU oversubscription. They ran 56 + 37 runnable threads against the ~6.7-core quota (cgroup throttled about 850k times). CBDebug had done 2 of 10 fits in 2 h; HAM had not finished its first position in 1 h 40 min.
  - Both were stopped, with their orchestrators g1b.sh / ham16b.sh stopped first, so no false CBD_DONE / HAM16_DONE was logged. No score or output had been written.
  - Their one-time markers were moved aside to /workspace/data/final/*.started.killed_*.
  - Both were restarted with the same code and steps, capped at 3 threads each (OMP / MKL / OpenBLAS): /workspace/orch/cap3.sh.
- 2026-12-18 00:39 UTC — effic bcn exited 1 at 00:30, as expected (BCN lesion features still being re-extracted). fixeff.sh reruns it once the features exist.

- 2026-12-18 01:15 UTC — **A73 am. 16 results (HAM10000 location test; corrected rows; originals superseded: pipeline mismatch).** Scored once: a3 loc_ham_am16 00:52, ablate ham_am16 01:14 (3-thread restart).
  - **vF-img-PD, reversed AUROC** (originals → corrected):
    - Inside: 0.811 → 0.813 (α 1, C 3).
    - Outside: 0.857 → 0.887 (α 1, C 10).
  - **vF-img-PD, clean AUROC:** inside 0.942 → 0.942; outside 0.945 → 0.951.
  - **vs DermLIP probes (unchanged: 0.541 / 0.614 inside, 0.849 / 0.844 outside reversed):**
    - Inside: +0.271 [0.242, 0.302] and +0.199 [0.173, 0.226].
    - Outside: +0.039 [0.018, 0.060] and +0.044 [0.025, 0.063].
  - **Ablation, reversed AUROC** (originals → corrected):

    | Arm | Inside | Outside |
    |---|---|---|
    | A1 masking alone | 0.649 → 0.655 | **0.718 → 0.951** (= its clean value: the masked view removes the outside disc completely) |
    | A3 | 0.658 → 0.659 | 0.762 → 0.827 |
    | A4 | 0.811 → 0.813 | 0.857 → 0.887 |
    | A6 | 0.809 → 0.812 | 0.881 → 0.913 |

  - **Interactions:**
    - A1: −0.212 → **+0.016 [−0.010, 0.041]**.
    - A4: −0.235 → −0.206 [−0.228, −0.184].
  - **Contrasts:** A1 − A0 outside −0.039 → +0.194 [0.171, 0.218]; A4 − A3 outside 0.096 → 0.061.
  - **Conclusion:** the mismatch caused HAM's anomalous masking-alone drop. HAM now matches PAD and BCN, where masking alone protects fully against the outside disc.
  - **Not rerun (unchanged):** A0, A2, A5 and the DermLIP probes. A3 − A2 and A4 − A5 are not re-formed (A2 / A5 per-image predictions never saved).
  - **Files:** complete_rows/loc_ham_am16.csv, ablation_rows/ham_am16.csv, ham_am16_interaction.csv; per-image scores in loc_ham_am16_scores.csv.gz and ablation_ham_am16_scores.csv.gz.

- 2026-12-18 01:16 UTC — **CBDebug location row (A73 am. 3 / 10; rebuilt location data; consistency check passed).** Scored 00:53 (3-thread restart). AUROC, vF-img-PD vs CBDebug (P16 location pipeline rerun on this machine, 15 runs):
  - Reversed test: disc inside 0.404 vs 0.361, +0.043 [−0.084, 0.161]; disc outside 0.445 vs 0.291, +0.153 [0.025, 0.261].
  - Clean test: inside 0.665 vs 0.563, +0.103 [0.011, 0.196]; outside 0.664 vs 0.496, +0.168 [0.064, 0.273].
  - Files: complete_rows/loc_cbdebug.csv, cbdebug_rerun/location/ (runs + per-image scores). ablate cbd is running.
- 2026-12-18 01:16 UTC — **Am. 12 BCN: rerun needed.**
  - abl12 bcn (started ~17:30) failed at 00:57 on its final self-check, after all fits. The refit of the am. 7 A3 value differed by 1.6e-6 (0.5930829 vs 0.5930845, GPU rounding); the check demanded < 1e-9.
  - Nothing was written or seen; am12.sh still logged AM12_DONE.
  - Engineering fix: the check now prints each difference and requires < 1e-4.
  - Rerun with 3 threads: /workspace/orch/am12b.sh, AM12B_START / AM12B_DONE. effeat cost also waits for AM12B_DONE, so the cost timing stays alone.

- 2026-12-18 01:52 UTC — **CBDebug location ablation (A0–A6), reversed AUROC.** ablate cbd 01:43; table2 01:47; CBD_DONE.
  - Erasure is what helps on CBDebug: A4 − A3 is +0.300 inside and +0.312 outside.
  - A6 (masked lesion + erasure, no whole image) is the best arm: 0.664 inside, 0.759 outside. A4 − A6 is −0.259 / −0.315.
  - Masking alone (A1) protects only with the disc outside: 0.544 vs A0 0.119 (+0.425). Inside it gives +0.012.
  - Files: ablation_rows/cbd*.csv; ablation.csv and ablation_interaction.csv regenerated.
- 2026-12-18 01:52 UTC — **Note.** Despite its traceback, the first abl12 bcn run logged 'abl12 bcn exit 0' at 00:57 (exit status lost in the wrapper). The am. 17 extension preflight therefore requires the rerun's 'abl12 bcn2 exit 0', AM12B_DONE and a non-empty bcn_am12.csv.

- 2026-12-18 02:10 UTC — **Scheduling / engineering (author: 'if restarting will save time go for it'):**
  - Problem: fixeff.sh's 'effic bcn' rerun (started 01:21) ran 58 threads against the ~6.7-core quota (cgroup throttling still rising). After 46 min it had not finished its first variant, and it starved abl12 bcn2.
  - Stopped (fixeff.sh first, then effic.py); no output had been written.
  - Relaunched with at most 3 threads: /workspace/orch/fixeff2.sh, same steps (effic bcn → 'effic bcn2 exit'; wait 'effic perf exit'; effic perf → 'effic perf2 exit'; EFF_BCN_FIX_DONE).
  - effic.py's 'Full == vF-img-PD' self-checks: the tolerance went from 1e-9 to 1e-4, and each check now prints its difference. This is the same engineering fix as abl12 (a GPU refit differed by 1.6e-6 there). PAD had already passed at 1e-9.

- 2026-12-18 02:53 UTC — **A73 am. 16 aggregation fix (author's repository review, item 2; engineering only).**
  - Finding: ablate.table() left the corrected am. 16 ablation rows out of ablation.csv, but its interaction glob included both ham_interaction.csv and ham_am16_interaction.csv. The 01:47 regeneration therefore put both HAM interaction versions into ablation_interaction.csv. Also, complete_table / complete_rows hold both HAM location versions, and the originals are not labelled superseded.
  - Historical outputs unchanged: ablation.csv, ablation_interaction.csv, complete_rows/loc_ham.csv, ablation_rows/ham*.csv are left exactly as they are. ablate.table()'s interaction glob now excludes _am12 / _am16 for any future rerun (not rerun now).
  - New canonical corrected tables: scripts/replication/final/canon.py → results/final/canonical/{ablation, ablation_interaction, complete_rows, superseded_ham}.csv.
    - HAM uses the am. 16 A1 / A3 / A4 / A6 rows and the A4 − A3, A4 − A6, A1 − A0 contrasts exclusively.
    - It keeps the unaffected A0 / A2 / A5 rows and A2 − A0.
    - A3 − A2 and A4 − A5 are marked 'unavailable' (A2 / A5 per-image predictions never saved).
    - Interactions come from ham_am16_interaction.csv only.
    - complete_rows uses loc_ham_am16.csv in place of loc_ham.csv.
    - superseded_ham.csv keeps the originals, labelled 'superseded: pipeline mismatch (Amendment 16)', for the side-by-side report.
    - Every active (benchmark, method, kind / arm / quantity, position, metric, test) key is asserted unique.
  - Tests: tests/final/test_canon.py (3 passed).
  - **Rule from now on:** all manuscript tables, plots, results documents and later analyses (incl. the am. 17 extension) read results/final/canonical/, never the historical aggregates.

- 2026-12-18 10:25 UTC — **Original queue finished; final lane repaired (engineering only, no scientific change).**
  - Done in the queue (03:19–07:54): effeat W/L s3_MSKCC / Dermnet / PATCH16; effic bcn2, step3, perf, perf2 (EFF_BCN_FIX_DONE); e8 MONET scores and p1pd e8; p1pd budget_bcn outside (LANE_A_DONE); abl12 bcn2 (AM12B_DONE, exit 0).
  - Failure at 07:55: 'effeat cost' crashed before timing anything. Cause: in cost(), `import common` picked up scripts/round8/common.py (armv3 puts it first on sys.path), so `C.load_df` was missing. 'effic table' and 'p1pd cost' then failed for want of efficiency_cost.json.
    - Fix: cost() uses the same module guard as lesion_src().
    - Rerun: /workspace/orch/fixcost.sh, 10:05–10:11, GPU alone. effeat cost2, p1pd cost2 and p1pd summary2 exit 0.
  - 'effic table2' then failed: the Step 3 rows' empty position is read back as NaN, so the (benchmark, '', 'Step 3 test') lookup failed.
    - Fix: fillna("") on position (one metric per key, checked).
    - effic table3 exit 0. Recommended light variant: **P3** (W blocks only, 8 PanDerm passes, no segmenter; 85 ms/image vs 387 ms Full). It is within 0.01 of Full on every Step 3 headline metric and within 0.02 on inside reversed AUROC (PAD E5, BCN E2).
  - Committed now: am. 12 BCN rows (bcn_am12*.csv), efficiency rows / tables / cost / recommendation, e8 MONET and vF-img-PD rows and scores, e9 budget and cost rows.
  - The am. 17 extension preflight now accepts 'effeat cost2 exit 0' and waits for COSTFIX_DONE.

- 2026-12-18 10:40 UTC — **Live status.** The original P1 queue is finished (all lanes; the final lane was repaired and rerun, see 10:25). The A73 am. 17 extension is running, validation-only development first (details, ETA and spend: docs/extensions/a7_a8_pad/STATUS.md). Spend US$12.88 of 25; ≈ US$16.5 projected; extension ETA ≈ 06:00 UTC on 2026-12-19.
