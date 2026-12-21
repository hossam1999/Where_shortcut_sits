# T4 overnight close-out — morning report (2026-12-21)

Written privately at 06:18 UTC; this copy was committed on the author's instruction afterwards (paths redacted; no per-image data, checkpoints, code or logs). Nothing was uploaded or submitted overnight, no one was contacted, and billing was not changed. The machine was left running.
Protocol: `protocol/PROTOCOL.md` (sha256 `87ff31ab…40be3e`, frozen 00:2x UTC before any new fit; committed copy `PROTOCOL_redacted.md` differs only by a redacted path) and `protocol/AMENDMENT_1.md`
(P2b extra folds, frozen before any adapted output). Every step is logged in `journal.jsonl`. All analyses are exploratory and post hoc
relative to the historical registrations.

## 1. Summary

- **The T4 training package adds no clean accuracy beyond a plain head on the same features.**
  - BCN nine-class: T4-9-Z − WZ = +0.0007 wF1 [−0.006, 0.007].
  - MILK10k: T4-Z − WZ = −0.0003 macro-F1 [−0.013, 0.012].
  - T4-9-Z's +0.026 wF1 over the PanDerm probe comes from the multi-block + zoom features (WZ − R0 = +0.025).
- **Its value is robustness to defined spurious cues.**
  - Binary location test: the masking control drops 0.40 AUROC vs T4's 0.000 (BCN), and 0.42 vs 0.004 (PAD).
  - Nine-class disc stress test: T4-9-Z drops ≤ 0.004 wF1. A clean WZ head loses 0.031 wF1 and 0.16 SCC recall. A correlated-trained control falls to 0.49 (primary +0.18 [0.156, 0.207]; the T4 models never saw that cue).
- **Partial PanDerm fine-tuning on MILK10k didn't help** (4 of 5 folds; fold 4 gated out by the time rule).
  - Adapted T4-Z − frozen T4-Z: −0.007 [−0.019, 0.003].
  - The direct fine-tuned head is worse (−0.064).
- **Previous results hold under the audits.**
  - Duplicate exclusion shifts T4-9-Z − R0 by ≤ 0.0003, and the historical criterion still holds.
  - Donor- and shared-image-aware intervals are wider, but none changes sign.
  - The MILK score recomputes exactly (0.5255).
- **T4-9-Z costs about 3.5× T4-9 at inference** (373 vs 108 ms/img on a V100, batch 1) and needs a segmentation model.
- **The MILK blind gap** (out-of-fold 0.5255 → blind 0.358) comes with a large predicted-class shift (SCCKA 8 % → 23 %). It can't be explained without labels.
- **All 49 old hashes are unchanged.** Nothing was pushed or submitted overnight, and the machine was left running.

## 2. Results

### P0 — audits of existing results (saved scores only)

**MILK10k route Z**
- **Scorer.** An independent recomputation of the pooled out-of-fold lesion macro-F1 gives 0.5254973, identical to the old scorer (difference 0).
  - Mean of the per-fold scores: 0.5179 (folds 0.506, 0.557, 0.479, 0.534, 0.513).
  - Out-of-fold coverage: 5,240 lesions, 2 images each; fold membership matches.
- **MAL_OTH** (9 training lesions) is never predicted. Its F1 is 0, which costs 1/11 of the score.
  - Its 9 lesions were predicted as BCC (8) and BKL (1).
  - Maximum p(MAL_OTH) is 0.009.
- **Both submission CSVs** (`lesion` and `lesion_id` headers):
  - 479 rows each, with IDs equal to the test metadata, and numerically identical.
  - Exactly one value ≥ 0.5 per row; the largest non-argmax value is 0.475.
  - Equal to the encoded saved test probabilities.
  - The uploaded copy cannot be verified locally.
- **Gap between out-of-fold (0.5255) and blind (0.358, author-reported).**

  | Class | Train lesions | Out-of-fold predicted | Blind-test predicted |
  |---|---|---|---|
  | BCC | 48.1 % | 56.5 % | 35.5 % |
  | SCCKA | 9.0 % | 8.0 % | 23.0 % |
  | BKL | 10.4 % | 6.8 % | 13.8 % |
  | AKIEC | 5.8 % | 4.0 % | 7.7 % |

  - The blind test set therefore differs from training in at least predicted composition.
  - Metadata also shifts: more head/neck and hand sites, and higher MONET ulceration (0.43 vs 0.36).
  - The blind labels are unavailable, so the cause can't be separated from metric or label shift.
- **Data audit.**
  - 0 exact duplicate labelled images, and 0 cross-fold duplicate groups.
  - There is no patient field, so patient independence can't be claimed.
  - Overlap with the encoder's pretraining data is unknown.

**A11 inside/outside location test** (`agg/p0_binary_a11.json`; A1 = the masking control; L0 = registered outside disc, L100 = registered inside disc)

| Data | A1 inside-trained drop L0→L100 | A1 outside-trained drop | T4 fixed-head drop | A1 inside drop − T4 drop |
|---|---|---|---|---|
| BCN | 0.398 [0.370, 0.431] | −0.052 [−0.062, −0.043] | −0.0005 [−0.0017, 0.0005] | 0.399 [0.370, 0.431] |
| PAD | 0.417 [0.363, 0.473] | 0.011 [−0.002, 0.023] | 0.004 [−0.000, 0.009] | 0.413 [0.359, 0.468] |

- The T4 five-position AUROC range is 0.0011 on BCN and 0.0044 on PAD.
- p < 0.0002 wherever the interval excludes 0: no draws landed on the other side.

**Hair donor dependence** (`agg/p0_binary_hair.json`)
- The test uses 389 unique donor images; the Kish effective number of donors is 359.
- Each donor gets one multinomial weight, shared across recipients, positions and splits. The design is crossed: recipient lesion × donor.

| Contrast | Crossed bootstrap | Lesion-only bootstrap |
|---|---|---|
| T4 − T2 worst-position AUROC, hair | +0.0113 [0.0048, 0.0180] | [0.0055, 0.0173] |
| T4 − T2, neutral | +0.0056 [−0.0008, 0.0120] | [−0.000, 0.0113] |
| Hair gain − neutral gain | +0.0057 [0.0037, 0.0078] | [0.0044, 0.0072] |

Accounting for donors widens the intervals, but the conclusions don't change.

**CBDebug shared-image dependence** (`agg/p0_binary_cbd.json`)
- One weight per unique ISIC image across splits: 897 unique images, 2,809 appearances.
- This analysis covers the paired intersection only, not the full CBDebug cohort.

| Test | T4 − CBDebug, shared-image weights | Old (independent-split) interval |
|---|---|---|
| Clean | +0.188 [0.141, 0.236] | [0.163, 0.213] |
| Reversed | +0.328 [0.280, 0.377] | [0.302, 0.355] |

The intervals are about twice as wide; the conclusion is unchanged.

### P1 — nine-class BCN: does the T4 package add anything beyond a clean head on the same features?

- **Arms.** W = clean head on T4-9's 4 blocks; WZ = clean head on T4-9-Z's 6 blocks.
  - The P1 clean-head recipe is used throughout: λ = 0, weight 1, and the same solver.
  - C is chosen from {0.3, 3, 30} by validation wF1. The chosen values were C = 3 on rs0–rs3, and C = 30 on the released split; rs4 was C = 3 for W and C = 0.3 for WZ.
- **Sealing.** The controls were sealed before scoring (seal sha256 `2f20d502…`).
  - The integrity check against the stored T4Z evaluation shows difference 0.
- **Bootstrap.** Lesion-disjoint rs0–rs4, equal split means, crossed re-split × lesion bootstrap, 10,000 draws.
  - On average 0.30 undefined class F1 per draw, counted as 0.

| Arm | wF1 | BACC | macro-F1 | AUROC_w | AP_w |
|---|---|---|---|---|---|
| W (clean, 4 blocks) | 0.6756 | 0.4304 | 0.4577 | 0.9117 | 0.7328 |
| WZ (clean, 6 blocks) | 0.6770 | 0.4283 | 0.4550 | 0.9137 | 0.7369 |
| T4-9 | 0.6662 | 0.4178 | 0.4412 | 0.9092 | 0.7266 |
| **T4-9-Z** | **0.6777** | 0.4291 | 0.4561 | 0.9128 | 0.7351 |
| R0 PanDerm probe | 0.6517 | 0.4096 | 0.4312 | 0.9010 | 0.7006 |
| R7 v7L | 0.6613 | **0.5302** | **0.4945** | 0.9108 | 0.7366 |

| Contrast (wF1) | Δ | 95 % CI |
|---|---|---|
| **T4-9-Z − WZ (primary)** | **+0.0007** | [−0.0062, 0.0073]; Bonferroni 99 % [−0.0084, 0.0095]; p = 0.86 |
| WZ − W (zoom effect, clean heads) | +0.0014 | [−0.0083, 0.0111] |
| T4-9-Z − T4-9 | +0.0115 | [0.0005, 0.0223] |
| T4-9 − W | −0.0094 | [−0.0200, −0.0003] |
| Interaction (T4-9-Z − WZ) − (T4-9 − W) | +0.0101 | [−0.0008, 0.0220] |
| T4-9-Z − R0 | +0.0261 | [0.0129, 0.0388] |
| WZ − R0 | +0.0254 | [0.0122, 0.0376] |
| T4-9-Z − R7 | +0.0164 (BACC −0.101 [−0.149, −0.042]) | [−0.0067, 0.0351] |

- **Per-class contrasts (T4-9-Z − WZ).**
  - Melanoma recall: +0.003 [−0.018, 0.020].
  - SCC recall: −0.005 [−0.083, 0.075].
- **Released split (leaky; lesion bootstrap).**
  - T4-9-Z − WZ: +0.0104 [−0.0025, 0.0232].
  - WZ − W: +0.0218 [0.0055, 0.0377].
  - T4-9-Z − R0: +0.089 [0.066, 0.112].
- **Reading.** On clean nine-class accuracy, T4-9-Z's gain over the PanDerm probe comes entirely from the features (the PanDerm blocks plus the zoom), not from the T4 training package.
  - A clean head on the same 6 blocks performs the same.
  - On the whole image, the T4 package costs about 0.009 wF1 against a clean head.

### P2a — MILK10k frozen: route-Z T4-Z vs clean heads on the same features (pooled out-of-fold, 5,240 lesions)

| Arm | Macro-F1 (official) [95 %] | BACC |
|---|---|---|
| T4-Z (route Z) | 0.5255 [0.4989, 0.5497] | 0.4772 |
| WZ clean, C = 3 | 0.5258 [0.4987, 0.5496] | 0.4779 |
| W clean, C = 3 (labelled "not R0") | 0.5174 [0.4897, 0.5421] | 0.4661 |

- **T4-Z − WZ:** −0.0003 [−0.0126, 0.0115]; Bonferroni 99 % [−0.0165, 0.0153].
  - SCCKA recall +0.015 [−0.002, 0.032]; MEL recall −0.004.
- **WZ − W:** +0.0084 [−0.0049, 0.0227]; MEL recall +0.024 [0.000, 0.049].
- **Caveat.** Route Z's C and λ were selected on these same folds, so its estimate is optimistic. W and WZ used a fixed C, with no selection.
- **Reading.** No MILK benefit from the T4 package beyond a clean head is detectable.

### P3 — BCN duplicate sensitivity (saved P1 predictions, frozen exclusion sets)

- **Pair recomputation.** Pairs were recomputed with the audit's own code, and the counts match the audit:
  - exact: 47 pairs (10 different-lesion);
  - pHash ≤ 2: 291 pairs (99 different-lesion);
  - cosine ≥ 0.99: 3,133 pairs (23 different-lesion).
- **Exact test-involved pairs per split:** [3, 0, 0, 0, 7].
- **Test images excluded per split (rs0–rs4):** exact [3, 0, 0, 0, 7]; conservative union [40, 43, 68, 40, 37].

| Exclusion | T4-9-Z − R0 wF1 | vs WZ | vs T4-9 | vs R7 | Historical criterion (+0.025 and 97.5 % lower bound > 0) |
|---|---|---|---|---|---|
| None | +0.0261 [0.0129, 0.0388] | +0.0007 | +0.0115 | +0.0164 | met (97.5 % [0.0109, 0.0409]) |
| Exact | +0.0259 [0.0127, 0.0387] | +0.0007 | +0.0115 | +0.0164 | met ([0.0106, 0.0406]) |
| Conservative | +0.0258 [0.0126, 0.0384] | +0.0011 | +0.0130 | +0.0157 | met ([0.0108, 0.0403]) |

- Removing duplicates changes every arm's wF1 by −0.001 to −0.004, and every contrast by ≤ 0.0015.
- Train/validation duplication can't be repaired by filtering the test set. It is reported separately in `agg/p3_pairs.json`.
- Similarity flags are not confirmed duplicates.

### P4 — nine-class BCN disc stress test (one defined shortcut: a disc correlated with melanoma)

- **Prerequisites (all verified).**
  - A8 BCN train/validation/test IDs are subsets of the E1 rs splits.
  - Test marks are identical across positions.
  - Disc zoom crops use the clean-image mask, so the crop doesn't change between positions.
  - Sealed T4-9-Z, T4-9 and WZ were available.
  - No new extraction was needed.
- **The cue.** It is A8's binary label, which is melanoma vs every other class.
- **Marking policy.**
  - Training: about 89 % of melanoma images marked vs about 10 % of the others.
  - Test (reversed): 13 % of melanoma (36 of 271 in rs0) vs 87–100 % of the others.
  - 858–898 marked out of 1,202–1,226 test originals per split.
- **Controls.**
  - Correlated WZ controls (one assigned view per original, P1 recipe) were fitted per split per training position.
  - C was selected on correlated validation; C = 3 in 9 of 10 fits.
  - Both positions were sealed before evaluating either (sha256 `95d125e5…`).
  - Clean-condition predictions reproduce the P1 saved predictions exactly (max abs 0).

| Model | Clean wF1 | Reversed inside | Reversed outside | Worst-position wF1 | SCC recall, worst |
|---|---|---|---|---|---|
| T4-9-Z (fixed head) | 0.6758 | 0.6714 | 0.6742 | **0.6714** [0.645, 0.695] | 0.270 |
| T4-9 (fixed head) | 0.6638 | 0.6614 | 0.6639 | 0.6614 | 0.279 |
| WZ clean (fixed head) | 0.6752 | 0.6443 | 0.6601 | 0.6443 [0.613, 0.674] | **0.126** |
| Correlated WZ, trained inside | 0.6482 | 0.4899 | 0.5913 | | |
| Correlated WZ, trained outside | 0.6610 | 0.5680 | 0.5326 | matched diagonal 0.4899 [0.459, 0.519] | |

| Contrast (worst-position wF1) | Δ | 95 % CI |
|---|---|---|
| **T4-9-Z − correlated WZ (primary)** | **+0.182** | [0.156, 0.207]; Bonferroni 99 % [0.150, 0.215]; BACC +0.119; MEL recall +0.203 |
| T4-9-Z − clean WZ (perturbation sensitivity) | +0.027 | [0.004, 0.051]; SCC recall +0.144 [0.036, 0.268] |
| T4-9-Z − T4-9 | +0.010 | [−0.003, 0.023] |
| WZ clean − correlated WZ | +0.154 | [0.122, 0.193] |

- **Clean-to-reversed drops.**
  - T4-9-Z, inside: 0.004 [−0.002, 0.011].
  - T4-9-Z, outside: 0.002 [−0.003, 0.007].
  - Clean WZ, inside: 0.031 [0.009, 0.054]; its SCC recall falls by 0.163 [0.053, 0.298].
- **Reading, with two important qualifications.**
  1. T4-9 and T4-9-Z were never trained on the correlated disc. Most of the primary contrast is therefore the damage the correlated training data does to the control. It does not show T4 resisting a shortcut it was exposed to.
  2. Against clean WZ with a fixed head (perturbation sensitivity only), T4-9-Z is more stable: SCC recall is protected and worst-position wF1 is +0.027.
  - This tests one binary-cue shortcut. It is not a universal robustness claim.

### P2b — partial PanDerm fine-tuning on MILK10k (last block + final norm, 12.6 M parameters)

- **Recipe.**
  - Trainable parts: `blocks.23` + `norm` (12,599,296 parameters) + a Linear(1024, 11) head.
  - AdamW with LR 1e-5 (encoder) / 1e-3 (head), weight decay 0.05, clip 1, batch 32, 3 epochs, FP32.
  - One random D4 view per image per epoch; the frozen prefix runs under no_grad and the model stays in eval mode; seed 20261221 + fold.
  - The training folds are route Z's.
- **Per fold.**
  - 786 steps, 299–319 s, peak 2.03 GB.
  - Losses fell from about 1.09–1.11 to 0.83–0.84. All trainable tensors changed, and no gradients were zero or non-finite.
  - Each checkpoint was sealed (sha256 in `checkpoints/p2b/train_f*.json`) before extraction.
- **Prefix parity.** L15/L18/L21 equal the frozen cache exactly (0.0) on every fold; the mean change in G is 0.150–0.155.
- **Parity of the frozen re-fit.** It reproduces route Z fold 0 exactly (max abs 0.0).
- **Folds completed: 0, 1, 2, 3.**
  - Fold 4 was not started: the Amendment 1 gate at 06:07 UTC (now + 95 min > 07:40).
  - The result is therefore NOT five-fold out-of-fold: it covers 4,192 of 5,240 lesions.
  - Frozen arms are restricted to the same lesions. Macro-F1 uses the official 11-class rule.

| Arm (folds 0–3, 4,192 lesions) | Macro-F1 [95 %] | BACC | MEL recall | SCCKA recall |
|---|---|---|---|---|
| T4-Z frozen (route Z) | 0.5242 [0.492, 0.553] | 0.4717 | 0.608 | 0.664 |
| WZ frozen (clean head) | 0.5241 [0.493, 0.552] | 0.4727 | 0.614 | 0.653 |
| T4-Z adapted | 0.5172 [0.487, 0.545] | 0.4679 | 0.617 | 0.661 |
| WZ adapted (clean head) | 0.5290 [0.498, 0.557] | 0.4770 | 0.614 | 0.659 |
| Direct adapted linear head (8 clean views) | 0.4534 [0.425, 0.480] | 0.4147 | 0.500 | 0.606 |

| Contrast (macro-F1) | Δ | 95 % | Bonferroni 99 % |
|---|---|---|---|
| **Adapted T4-Z − adapted WZ (primary)** | −0.0118 | [−0.0258, 0.0011] | [−0.0309, 0.0046] |
| **Adapted T4-Z − frozen T4-Z (primary)** | −0.0070 | [−0.0190, 0.0030] | [−0.0233, 0.0049] |
| Adapted WZ − frozen WZ | +0.0049 | [−0.0047, 0.0143] | |
| Frozen T4-Z − frozen WZ (same folds) | +0.0001 | [−0.0136, 0.0138] | |
| Change in T4-Z benefit after adaptation | −0.0120 | [−0.0244, −0.0013] | |
| Direct head − adapted T4-Z | −0.0638 | [−0.0935, −0.0338] | |

- **Fold-0 pilot (protocol scope a; 1,048 lesions).**
  - Adapted T4-Z − adapted WZ: −0.0146 [−0.0455, 0.0108].
  - Adapted − frozen T4-Z: −0.0128 [−0.0400, 0.0036].
  - Same direction as the 4-fold result.
- **Reading.** Partial fine-tuning didn't improve MILK10k.
  - The clean head gains about +0.005 (not significant).
  - The T4 head loses about 0.007, so T4's package gives slightly less after adaptation (95 % interval just excludes 0; exploratory).
  - The end-to-end fine-tuned linear head is clearly worse than any feature-reuse head.
  - Nothing here supports fine-tuning for a resubmission.

### P5 — inference cost: whole-image T4-9 vs T4-9-Z (live U-Net segmentation, or cached box)

- **Setup.** Isolated Tesla V100-SXM2-32GB (no other GPU job), batch 1, FP32 encoder, 8 views.
  - 96 deterministic rs0 training originals (the first 96 feasible images by sorted ID), after 10 warm-up images.
  - Three passes in alternating order, 288 timings per method.
  - The U-Net runs FP16 autocast, as in its original code.

| Method | Median ms/img | p95 | Throughput img/s | Peak GPU GB |
|---|---|---|---|---|
| T4-9 (whole image) | 108 | 109 | 9.29 | 1.31 |
| T4-9-Z, cached mask | 331 | 387 | 2.98 | 1.31 |
| T4-9-Z, live U-Net segmentation | 373 | 421 | 2.67 | 1.33 |

- **Components (median ms).**
  - Shared: decode + preprocess 19; whole-image encoder 87–89; head 0.4–0.5.
  - T4-9-Z only: segmentation 36; crop + preprocess 46–51; zoom encoder (8 D4 views) 184.
- **Paired overhead vs T4-9.**
  - Cached mask: +223 ms median (p95 +279), 3.1×.
  - Live segmentation: +265 ms (p95 +313), 3.5×.
- **One-time cold start:** imports 7.1 s, PanDerm-L load 23.3 s, U-Net load 1.6 s.
- **Head parity** against the saved predictions (the cache is float16, live inference is float32): max abs probability difference 0.0008 (T4-9) and 0.005 (T4-9-Z).
- **Reading.** T4-9-Z costs about 3.5× the whole-image model per image, and it needs a segmentation model at inference. Most of the extra cost is the second 8-view encoder pass on the zoom crop, not the segmentation.

## 3. Primary contrasts (Bonferroni 99 %, denominator 5)

| # | Contrast | Metric | Δ | 95 % | Bonferroni 99 % |
|---|---|---|---|---|---|
| 1 | P1 T4-9-Z − WZ (BCN lesion-disjoint) | wF1 | +0.0007 | [−0.0062, 0.0073] | [−0.0084, 0.0095] |
| 2 | P2a frozen T4-Z − WZ (MILK, 5 folds) | macro-F1 | −0.0003 | [−0.0126, 0.0115] | [−0.0165, 0.0153] |
| 3 | P2b adapted T4-Z − adapted WZ (folds 0–3) | macro-F1 | −0.0118 | [−0.0258, 0.0011] | [−0.0309, 0.0046] |
| 4 | P2b adapted T4-Z − frozen T4-Z (folds 0–3) | macro-F1 | −0.0070 | [−0.0190, 0.0030] | [−0.0233, 0.0049] |
| 5 | P4 T4-9-Z − correlated WZ (worst position) | wF1 | +0.182 | [0.156, 0.207] | [0.150, 0.215] |

- Only contrast 5 excludes 0, with the qualification in P4: the T4 models never saw the correlated cue.
- Contrasts 1–4 are not equivalence claims: their intervals cross 0.
- Every analysis had 10,000 usable draws.

## 4. Manuscript correction list

1. **Page 2, "We did not evaluate T4 on the original nine-class benchmark."** This is no longer true.
   - T4-9 was evaluated on the released nine-class split and on five lesion-disjoint re-splits.
   - T4-9-Z passed T4Z-20261220-v1.
   - Either rewrite the sentence and cite the nine-class results, or state that they are post hoc extensions.
2. **Whole-image T4 vs T4-Z.**
   - T4-9 and T4-11 take the whole image.
   - T4-9-Z and T4-Z also need lesion localization at inference (U-Net masks trained on external data, then ring-zoom crops). Its latency is in P5.
   - The 0.358 blind MILK score is from T4-Z.
   - Name the variant every time a number is quoted.
3. **Full CBDebug cohort vs the paired intersection.**
   - Table 2 and the abstract's CBDebug comparison use the 560–565-image intersection per split, not the full 618-image cohort.
   - The intersection images recur across splits (897 unique images, 2,809 appearances). Shared-image intervals are about twice as wide (P0).
   - Say "on shared images", and report the dependence-adjusted intervals.
4. **Development vs blind scores.**
   - The MILK out-of-fold score of 0.5255 was obtained with C and λ selected on the same folds, so it is optimistic.
   - The blind 0.358 is the only external test score.
   - Never present 0.5255 as test performance.
   - Likewise, the BCN released split leaks lesions (90.4 % of test lesions are in training), so released-split numbers are not generalization estimates.
5. **Historical registrations vs post hoc work.** These are post hoc and exploratory:
   - the T4-9b, T4-9-Z and T4-LP registrations (adaptive; registered after a solution search);
   - MILK route Z;
   - everything here (P0–P5).
   - The September PREREGISTRATION_FINAL.md is unrelated, and it was not touched.
6. **Stale docs.** These need the author's update; they were not edited, because pushing is forbidden in this queue.
   - `docs/extensions/multiclass_final/STATUS.md`:
     - row 6 still says "route B … fold development running";
     - the chronology stops at 00:05 UTC;
     - there is no blind-score row in the table (the blind score was added to STATUS later as a separate line).
   - `registrations/MILK10K_ADDENDUM_A1.md`: the deadline and route statements (22:00 / 00:00 / 03:00 UTC, "route B processes stay paused") are superseded.
   - `registrations/MILK10K_PLAN.md`: the header still reads "draft; not yet frozen; nothing downloaded or run".
   - `CLAIMS.md`: "Nine-class shortcut robustness (not tested)" is now partially tested (P4, one cue, with the qualifications above).
   - Wherever T4-9-Z is called the "primary multiclass variant", add P1: it equals a clean head on the same features.
7. **The claim "T4 improves nine-class accuracy"** should become "the PanDerm multi-block + zoom features improve it; the T4 training package adds no accuracy on clean data".
   - The robustness benefit of T4's package is shown only for the defined disc cue (P4) and the binary tasks.
8. **The "uses external data" answer for MILK10k:** Yes. Frozen pretrained PanDerm-L and externally trained U-Net masks were used, and the encoder was not trained on MILK10k. P2b is the only MILK fine-tuning, and it is private and unsubmitted.

## 5. Failures, skips and engineering repairs

Engineering repairs. All were logged; none changed a scientific choice, and all were made before the affected outputs existed.
1. **p2b benchmark failed** on `assert not lin_probe`. `pooled()` now uses PanDerm's `lin_probe` standard path, `norm(x)[:,0]`.
   - Extraction-path parity on the original encoder: W 0.0, Z 0.00049.
2. **P0 hair crashed** on a CUDA/CPU tensor mix. CUDA was hidden for the binary audits, and the job was rerun.
3. **The P5 script imported the wrong `common` module**, through a `sys.path` side effect. It now loads `v7l_p1/common.py` by file path. This was caught before the run.

Skips, scope limits and things that couldn't be verified:
4. **P2b five-fold out-of-fold is infeasible** (about 85 min per fold on the single GPU).
   - Fold 0 ran as the protocol pilot.
   - Amendment 1 added further folds under an outcome-blind time gate: folds 1, 2 and 3 completed; fold 4 was gated out at 06:07 UTC.
5. **P2a used a W clean control, labelled "not R0".** The PanDerm R0 single-view linear-probe features don't exist for MILK, and creating them would have needed new extraction.
6. **P3 pair lists were never saved historically.** They were recomputed with the audit's own code; all counts match.
7. **Unverifiable items.**
   - Image-level MILK out-of-fold predictions were never stored, so lesion averaging was checked from the code only.
   - The identity of the uploaded CSV can't be verified locally.
   - Remaining account credit can't be read: the container key lacks `user_read` (HTTP 401).
8. **p-value display.** p values printed as 0.0 mean no draw fell on the other side; report them as p < 0.0002 (10,000 draws).
9. **Not done by design.** No ConvNeXt_Milk10k download or comparison, no leaderboard submission, no push, no architecture search.

## 6. Limitations

- **All post hoc.** Everything here is post hoc and exploratory relative to the historical registrations. The Bonferroni correction covers only the five predeclared primary contrasts.
- **MILK10k.**
  - There is no patient identifier, so patient independence can't be claimed.
  - Pretraining overlap is unknown.
  - Route Z's settings were selected on the same folds as its out-of-fold score.
  - The blind test labels are unavailable, so the 0.5255 → 0.358 gap cannot be attributed.
  - MAL_OTH (9 lesions) is never predicted by any arm.
- **P2b.**
  - It adapts only the last block and the final norm, with one recipe (3 epochs, LR 1e-5 / 1e-3), no tuning and FP32 (V100, no BF16).
  - It is not five-fold unless stated, so the fold-level estimates are noisy (about 1,050 lesions per fold).
- **P4.**
  - It tests one binary-cue shortcut (a disc correlated with melanoma). T4-9/T4-9-Z never saw that correlation during training.
  - The large primary contrast mainly shows that correlated training harms a clean-head control.
  - T4-9-Z vs clean WZ is perturbation sensitivity only.
- **BCN.**
  - The released split leaks lesions.
  - Lesion-disjoint test sets share images across re-splits; the crossed bootstrap accounts for this only approximately.
  - Similarity-based duplicate flags are not confirmed duplicates.
  - Train/validation duplication remains.
- **P5.** One GPU type and batch 1, with local-disk decode. Cached-mask timing excludes the cost of producing the mask. Production latency would differ with batching or FP16.

## 7. Costs and runway

- **Rate.** US$0.18651/h (platform `dph_total`; flat rent, so compute added no charge).
  - Spend at receipt (00:20 UTC): US$24.40.
  - Spend at report time (06:2x UTC): about US$25.5. At the 08:20 window end it will be about US$25.89.
  - This queue's incremental cost is about US$1.5, all of it rent.
- **Ceiling.** US$28 including the US$1 reserve.
  - If the machine idles from now, the US$27 usable limit is reached at about 14:17 UTC today, and US$28 at about 19:39 UTC.
  - That leaves about 8 h of idle runway before the reserve.
- **Remaining account credit can't be verified**: the container key lacks `user_read` (HTTP 401). No new paid resources were used, and the limits were not changed.

## 8. Reproducibility, archive and integrity

- **New work.** Only in a private run directory (not in the repository), with these folders:
  - `protocol/`: PROTOCOL.md, AMENDMENT_1.md, the old-hash lists;
  - `code/`: every script that produced an output;
  - `logs/`;
  - `checkpoints/`: sealed P1/P4 controls, P2b adapted encoders and seals;
  - `preds/`: private lesion/image-level predictions;
  - `agg/`: aggregate JSON + `agg/csv/*.csv`;
  - `journal.jsonl`: append-only, UTC.
- **Seals.**
  - Protocol `87ff31ab…`.
  - P1 controls `2f20d502…`; P4 controls `95d125e5…`.
  - P2b checkpoints: sha256 in each `train_f{k}.json`.
  - Amendment 1: sha256 in the journal.
- **Integrity.**
  - All 49 pre-existing result files hash identically before and after: t4z_v1 seal/predictions, the route-Z final state and dev predictions, both MILK CSVs, the MILK PanDerm features, and t4zb predictions. See `protocol/old_hashes_after_check.txt`.
  - The repository worktree is unchanged: HEAD = the remote tip = `94787b2`, and the only untracked file is the usual x1 manifest.
  - `PREREGISTRATION_FINAL.md` and the A7/A8 `PROTOCOL.md` were not touched.
- **Inventory and archive.**
  - Inventory: `INVENTORY_SHA256.txt`, the sha256 of every new file.
  - Private archive: a local zstd tar of the whole run directory (sha256 `ae05f5eef223d4e9de63b9b10a6fb914f8f1046c0d6a2386e441237fd78e2f5d`), kept off the repository.
  - The archive was never uploaded.
  - **The workspace is not a persistent volume**: the archive is lost if the instance is destroyed or recycled. Copy it off-box yourself before any destroy.
- **Reproduce.** Scripts in the private run directory's `code/` (not committed):
  - `code/p1.py dev|seal|score`, then `p1_eval.py`;
  - `p2a.py fit`, then `p2_eval.py p2a|p2b|p2b_all`;
  - `p2b.py train|extract --fold k`, then `p2b_fit.py`;
  - `p3_pairs.py`, then `p3_eval.py`;
  - `p4.py dev|seal|score`, then `p4_eval.py`;
  - `p5_timing.py`, `p0_milk.py`, `p0_binary.py a11|hair|cbd`;
  - `make_agg.py` builds the CSVs.
  - Statistics: 10,000 draws with seed 20261221 everywhere.

## 9. Recommendation and the next decision for the author

**Recommendation**
1. **Recast the paper's claim.**
   - The accuracy gains (BCN nine-class, MILK10k) come from the PanDerm multi-block + lesion-zoom features. A clean head on those features matches T4.
   - T4's distinct contribution is robustness to defined spurious cues:
     - binary location: masking control vs T4, 0.40 vs 0.00 AUROC drop;
     - hair;
     - the nine-class disc, where SCC recall is protected.
   - Present T4-9-Z as "features + T4 robustness training", not as an accuracy method. Apply the corrections in §4.
2. **MILK10k.**
   - Don't fine-tune or resubmit on this evidence. Partial fine-tuning lowered the T4 head and only nudged the clean head (+0.005, not significant).
   - If you want one more leaderboard entry, the only defensible candidate is the WZ clean head (frozen). It equals T4-Z out of fold, so no gain is expected.
   - Explain the 0.358 blind score as unexplained shift plus an optimistic development estimate.
3. **Report P4's primary contrast** with its qualification. The fairer statement is T4-9-Z vs clean WZ (+0.027 worst-position wF1, perturbation sensitivity).

**Decisions that need your authorization (nothing was done):**
- (a) Whether to commit the aggregate results (this report, `agg/csv/*.csv` and `agg/*.json`; no per-image data, paths or checkpoints) and the stale-doc fixes to the repository.
  - `agg/*.json` contains no image IDs. `p3_pairs.json` holds only counts; the exclusion IDs live in `preds/`.
- (b) When to stop or destroy the instance. The usable budget runs out at about 14:17 UTC. Copy the private archive off-box first, because the workspace is not persistent.
- (c) Any further MILK10k submission (recommended: none).


## Erratum (added at commit)
- PROTOCOL.md says "V100 16 GB"; the device is a Tesla V100-SXM2-32GB (P5). No choice depended on it.
- Aggregate files are in `results/extensions/overnight_20261221/` (`*.json`, `csv/*.csv`).
