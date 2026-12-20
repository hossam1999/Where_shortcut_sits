# T4 benchmark addendum: private registration (append-only; outside Git)

- **Registration ID:** T4B-20261220-v1
- **Frozen:** 2026-12-20, about 14:20 UTC, before any fit or score under this addendum.
- **Authorization:** Hossam's message of 2026-12-20, about 14:10 UTC: "I authorize the two internal benchmark experiments in the attached brief…"
- **Brief:** T4_BENCHMARK_AGENT.md. **Kit:** T4_Benchmark_Kit.zip. The hashes are in `input_hashes.json`.
- **Kit location:** `<WORKSPACE>/t4_bench_kit/kit`, unmodified. No path-only changes were needed.
- **Code fingerprint** (agent_run.snapshot): `ab951ebe56786869400a958bd568e4969dc3534fdc153111ec989b5329116f89`.

## Checkout

- **HEAD:** `dab77260b47c291159533ba94faba1cc0df15d7d`. This is the pinned snapshot and the remote branch tip.
- **Worktree:** clean except one pre-existing untracked file, `results/extensions/x1_followup/x1_manifest.json`.

**Remote freeze blocked.** The brief forbids repo writes and pushes, so the A8-style remote freeze (commit and push) cannot be done. This
local record, its sha256 in `run_log.jsonl`, and the runner's `registration.json` tag serve as the freeze. Blocker recorded as required.

## Preflight results

- **Kit tests:** 11 / 11 pass, 0 skips.
- **Audit:** every feature cache is present (cbd224, bcn, bcnloc_inside, bcnloc_outside, cbdloc_*). The output namespace did not exist
  beforehand.
- **Earlier private inventories, re-verified by sha256:**
  - x2: 116 / 116;
  - x2_final: 128 / 128;
  - x3: 32 / 32.
  - The mutable lock files are not compared.
- **No prior equivalent study.** No full-618 T4 or nine-class T4 evaluation was found in the repository or private stores.
- **Locks:** a7_a8_pad run.lock and run_gpu.lock are free. No other extension job and no GPU process.
- **Resources:** about 267 GB RAM available; 62 GB free disk.
- **Synthetic timing at BCN dimensions** (29,350 rows × 4,096 features, K = 9): one objective 0.3 s; one fit 47 s (154 steps).
- **T4 restoration check.** No complete T4 numeric state exists:
  - the A8-P3 checkpoints hold predictions only;
  - the X3 checkpoints hold T4 head weights and statistics but not the LEACE map.
  - So the bundled reconstruction branch is used (`stages.fit8` with the frozen choices), with parity below 1e-9 required on every old
    clean row before merging.

## Priority 1: CBDebug, original ISIC test (primary)

**Splits.** P16's five original partitions: 1,822 train / 154 val / 618 test, 2,594 distinct originals, verified by `cbd_manifest`.

**T4 frozen A8-P3 settings:**

| split | C | λ |
|---|---|---|
| 1 | 0.3 | 1 |
| 2 | 0.3 | 1 |
| 3 | 0.3 | 1 |
| 4 | 0.3 | 0.01 |
| 5 | 0.3 | 0.01 |

**Retained training and validation rows (P3 feasible subset of P16, labels verified):**

| split | train (of 1,822) | val (of 154) |
|---|---|---|
| 1 | 1,770 | 145 |
| 2 | 1,766 | 144 |
| 3 | 1,766 | 146 |
| 4 | 1,768 | 145 |
| 5 | 1,769 | 145 |

**Test.** All 618 images per split, with whole-image cbd224 features: no disc, no mask, no flags.
- The old clean T4 rows (565 / 570 / 568 / 567 / 566) are reused.
- The new rows are scored by the same frozen head: 53 / 48 / 50 / 51 / 52, 254 appearances in total.

**Baseline.** P16 `cbdebug_scores.csv.gz`, method CBDebug, seeds 1–3, positive class = malignant (label 1). The mean must equal
0.49758537.

**Endpoint.** Mean over the five splits of full-test AUROC. The baseline takes per-seed AUROC, then the seed mean.

**Published point:** 0.580 ± 0.116. This SD is not a confidence interval.

## Priority 2: BCN20000 nine-class, released split (primary)

- **Partition:** released, 9,930 / 1,241 / 1,242. 1,123 test images have their lesion represented in training (disclosed).
- **Classes, in released label order:**

  | label | class |
  |---|---|
  | 0 | melanoma |
  | 1 | squamous cell carcinoma |
  | 2 | nevus |
  | 3 | basal cell carcinoma |
  | 4 | seborrheic keratosis |
  | 5 | actinic keratosis |
  | 6 | solar lentigo |
  | 7 | dermatofibroma |
  | 8 | vascular lesion |

- **T4-9 design.** A nine-logit softmax on frozen PanDerm-L W blocks with within-class LEACE (presence plus the three BCN flags under the
  existing eligibility rule), per-block standardization, unit norms and an L2 penalty.
  - Each feasible training original contributes a clean / inside / outside triplet.
  - The 220 infeasible originals are clean-only singletons with full weight. By class: [76, 0, 109, 20, 6, 3, 4, 0, 2].
  - 9,710 of 9,930 training originals are feasible.
  - Training flag counts: mvig_in_roi 572, mvig_any 6,075, inkmark_in_roi 164; missing 0.
- **Grid.** C ∈ {0.3, 3, 30} × λ ∈ {0.01, 0.1}. Selection by clean validation weighted F1. Ties go to the smaller λ, then the smaller C.
  One iteration-limit retry is allowed; the run stops if a strict majority of fits fail.
- **Freeze.** The chosen training-only model is frozen, with no train-plus-validation refit. Its state sha256 is sealed before
  `bcn_score`.
- **Baseline.** The P26 probe probabilities `results/replication/panderm/lp/bcn20000.csv`, all 1,242 test images. The reference must
  reproduce 0.766855 / 0.646680 / 0.951398 / 0.841727 (weighted F1 / BACC / weighted OvR AUROC / weighted AP).
- **Published point:** 0.772 weighted F1. **Historical context:** the v7L weighted F1 of 0.814; a win over the probe alone is not a win
  over v7L.

## Statistics, corrections and stop rules

- **Bootstrap.** 10,000 paired draws, seed 20261220.
  - BCN is clustered by lesion.
  - ISIC draws unique image ids globally, with the same multiplicity across splits and both methods.
  - The intervals condition on the five splits and three baseline seeds.
- **Intervals.** Ordinary 95 % and Bonferroni 97.5 % for the two primaries; k = 2 even if one is blocked. At least 9,900 valid draws are
  required for each primary.
- **Verdict per task:**
  - (a) coverage and compatibility;
  - (b) the primary point exceeds the published value (0.580 / 0.772);
  - (c) the adjusted lower bound vs the paired reproduction is above 0.
  - "Target met" only if (a), (b) and (c) all hold.
- **Stops:** mismatch, unavailable features, import conflict, failed convergence, leakage, parity ≥ 1e-9, time or cost. An integrity or
  cost issue affecting both studies stops both; a scientific loss never stops the other study.
- **No:** fallback model, new encoder, new artifact, alternative threshold, post-score rescue, grid change or repeat scoring.

## Budget and time

- **Spend at freeze:** US$22.52 (rate US$0.1865 / h, including idle time).
- **Commitments:** 0. **Cap:** US$25 cumulative.
- **Fixed end:** 2026-12-20 20:10:00 UTC, epoch 1797797400. This is 6 h after the start of the addendum, about 14:11 UTC, and is the
  earliest of 6 h, the budget with its US$1 reserve (about 22:10 UTC) and the owner's deadline (none stated beyond the cap).
- **Forecast:**

  | stage | forecast |
  |---|---|
  | CBDebug | ≤ 0.5 h |
  | BCN development | ≤ 1.5 h |
  | BCN scoring | ≤ 0.3 h |
  | rebuilds and closeout | ≤ 0.7 h |
  | total | 3.0 h (about US$0.56) |

- **Gate before each stage:** spend + commitments + forecast + max(1, 15 % of forecast) ≤ 25.

## Private paths

- **Runner output:** `<WORKSPACE>/data/extensions/t4_bench_v1`.
- **Record:** `<WORKSPACE>/data/extensions/t4_bench_v1_record`.
- **Backup:** `/workspace` is not a persistent volume (`workspace_is_volume: false`). No off-instance copy is authorized or made.
