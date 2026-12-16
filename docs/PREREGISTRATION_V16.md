# v16 — G+L trained with repeat-photo consistency and within-patient diagnostic ranking (registration)

Registered 2026-12-16 (UTC time in the commit; A72 amendment 13). It follows the author's brief "V16 | Train on repeat photographs and
differences between lesions in the same person" and its prototype `V16_Prototype.zip` (sha256 `cc4f6ca0…dd45`; `v16.py`
`fd845216…0f7c`, `compare_v16.py` `fc6ef0b5…1dd1d`, `pilot.py` `0dddfbaa…bd`, `test_v16.py` `0999f52e…759`). The four files are
copied unchanged into `scripts/replication/v16/`, and the prototype's 9 tests pass.

## 0. Disclosure and the author's new success definition

- **Adaptive.** v16 was designed after these test results were seen: v8–v15 outcomes, including the strongest control scores (v13
  G+L @A on HAM 1,402 / 1,503; G and G+L on PAD 379 / 461). Not seen: any v10 or v12 test score.
- **New success definition (recorded prospectively).** Unseen-patient performance is now a required condition of overall success.
  - v16 therefore includes its own PAD patient-disjoint comparison, run after v16 is frozen.
  - This applies the author's earlier hold ("the PAD check runs on a winning solution") to v16's own success definition. The held
    v13 / v14 grouped runs stay unrun under their own decisions.
  - A stopped or missing run cannot qualify as a win.
- **Training supervision beyond images.** v16 uses lesion IDs (HAM, PAD) and patient IDs (PAD) during fitting, plus manual HAM masks
  and predicted PAD masks through L. At inference it needs one image and its mask. This is disclosed in every comparison with the
  official image-only probes.

## 1. Data checks done before registration (no fit)

- **PAD metadata join:** `pilot.align_pad` on the PAD-UFES `metadata.csv` gives 2,298 / 2,298 images, 1,373 patients and 1,891
  (patient, lesion) groups. The `PAT_<id>` convention equals v13's cluster keys.
- **Diagnosis consistency:**
  - No lesion has conflicting diagnoses (PAD and HAM; HAM has 7,470 lesions).
  - 179 PAD patients have more than one diagnosis.
- **E7 PAD training partition** (1,493 images): 165 repeated lesions and 98 informative patients, giving 155 cross-diagnosis lesion
  pairs. HAM training: 1,380 repeated lesions (ranking disabled on HAM, as the brief specifies).
- **Grouped folds:**
  - `v16.patient_folds(y, d.cluster)` in v13's exact E7 order is identical to `v13sec.folds()` for all 2,298 images (assignment
    sha1 `9cc2d81c00ab…`).
  - In each fold, test is fold k, validation is fold (k+1) mod 5, and training is the rest.
  - Training partitions have 211–222 repeated lesions and 104–111 informative patients (192–201 pairs).
- **Exact duplicate files:** 16 groups of byte-identical PAD files, each a pair.
  - None crosses patients. Each pair is filed under **two different lesions of the same patient**, and 13 of the 16 carry
    different diagnoses (metadata noise).
  - This affects at most 2–3 of the 155 E7 training pairs, which is not material, so no separate duplicate sensitivity fit is
    declared. The counts are reported per partition.
  - Six of the groups straddle the E7 training / test boundary. The duplicate-exclusion sensitivity in §5 covers them.

## 2. Method (frozen; the prototype's numbers)

- **Inputs:** cached v13 G (1,024) and E7 L (7,168); same sources and masks as v13.
- **Model:** one multinomial classifier on [G, α·L] with v13's training-only standardisation and per-block unit norm.
- **Objective:** Σ CE + ‖W‖²/(2C) + n·0.25·(repeat-lesion consistency) + n·0.05·(within-patient ranking softplus(−m)).
  - Both terms are exactly as in `v16.py`.
  - Each repeat lesion is averaged once; each informative patient gets equal weight.
  - Pairs never cross partitions.
- **HAM:** consistency only (ranking 0; lesion groups only).
- **Solver:** the prototype's CPU L-BFGS-B, float64, maxiter 2000, ftol 1e-10, threads capped at 4. It is used for v16 and for its
  own plain-G+L ablation, so the new terms are identifiable at the same solver. No GPU port.
- **Settings:**
  - On original E7: the frozen G+L base, i.e. PAD α 1, C 1 and HAM α 1, C 10.
  - On grouped PAD: in each fold, the G+L base is selected with v13's grid (α ∈ {0.25, 0.5, 1, 2}, C ∈ {0.1, 1, 10, 100},
    accuracy on that fold's validation partition, ties to smaller α then smaller C). The same α and C are used for v16 and its
    ablations.
- **Infeasibility:** a training partition with no repeated lesion, or (PAD) no informative patient, is reported as infeasible there.

## 3. Pilot (after this registration; feasibility only, not a gate)

`pilot.run` on the 1,493 E7 PAD training rows only: 3 patient-grouped folds, seed 16. It reports v16 vs G+L (same settings): eligible
patients, pairs, fixed / broken, accuracy, macro-F1 and log loss. If the data checks pass, the three evaluations run whatever the
pilot shows. Hyperparameters stay frozen.

## 4. Three required evaluations and the locked roster

| Evaluation | Score | Clusters |
|---|---|---|
| HAM E7 T2 | accuracy, 1,503 | lesion |
| PAD E7 T3 | accuracy, 461 | patient |
| PAD patient-disjoint (5 folds above) | pooled out-of-fold accuracy over 2,298 (total correct / total held out) | patient, resampled within fold |

**Core roster.** Every core method is refitted in every evaluation. On grouped PAD, each is refitted inside each fold's training
partition.

| Name | E7 cells | Grouped cells |
|---|---|---|
| `Open` | official reproduction (saved) | official code on the fold CSVs |
| `DermLIP_ViT`, `DermLIP_PanDerm` | E7 gate predictions (saved) | official code on the fold CSVs |
| `G` | v13 G | v13 head, C selected on fold validation |
| `GL` | v13 G+L tuned | G+L, α and C selected on fold validation |
| `GL_at_A` | v13 G+L @A | v13-A selection in the fold, then G+L at A's α and C without R |
| `V13_A` | v13 A | v13-A selection in the fold (R from the cached v13 PAD R) |
| `V14` | v14 | GL-selected base in the fold; inner 5-fold grouped cross-fit (seed 14) on the fold's training rows; bank = fold training |

**E7-only roster** (every other completed classifier on T2 and T3 at registration; saved predictions; no grouped refit):

- v8: `v8`, `v8L`.
- v9: `v9`.
- v11: `A`, `A-small`, `A|wf1-selection`, `G`, `G+Lm`, `G+Lz`, `L`, `P+L`.
- v13: `A-shuffled`, `G+R`, `L`.
- v14 controls: unmatched retrieval; matched, views averaged.
- v10 or v12 are added if their T2 / T3 predictions exist when v16 is frozen.
- The T3-only sensitivity `A|G from P27 copies` (v11) is included on PAD.

These references were not refitted on grouped PAD, so **any claim over them on unseen patients is blocked**, and the report says so.
v15 (development only) appears in the validation table.

**Decision.**
- Each cell is v16 accuracy minus the reference's, by paired cluster bootstrap (`compare_v16.compare`): 10,000 draws, seed 20261215;
  for grouped PAD, patients are resampled within folds and counts pooled.
- One joint Holm family covers **every** cell above. The manifest check is adapted so each evaluation can have its own roster.
- **v16 succeeds overall only if every cell has a positive difference and a two-sided Holm-adjusted p < 0.05.** Each individual
  verdict is reported whatever the overall result.
- Also reported:
  - the unweighted mean of fold accuracies and patient-equal accuracy;
  - 95 % intervals, raw and adjusted p, and both discordant counts;
  - the finite resolution (1 / 10,000) for zero tails;
  - per-class recall, macro-F1, calibration and class support.
- Earlier versions' families keep their original scope.

## 5. Attribution, audits and sensitivities (descriptive)

- **Ablations** at the same settings and solver, on all three evaluations:
  - plain G+L (prototype solver);
  - consistency only;
  - ranking only (PAD);
  - both (= v16);
  - a diagnostic that shuffles the lesion pairing within diagnosis on training rows.
- **Duplicate sensitivity:**
  - Suspect groups are exact-file-hash groups plus near duplicates (DermFM-Zero G cosine ≥ 0.98) across different patients.
  - Every arm is re-scored with suspect images removed, and the fraction of suspect groups is reported.
- **Overlap sensitivity:** the 19 images flagged by the DermFM-Zero overlap audit (18 HAM, 1 PAD) are excluded.
- **Segmentation exposure:** the U-Net was trained on HAM + ISIC 2018 masks. This is disclosed.
- **Location (E5 / E2):** only after overall success and under the author's conditions. Otherwise it is unrun.

## 6. Order, markers and budget

1. Push this registration.
2. Run the pilot.
3. `freeze`: writes `results/v16/frozen.json` with the roster and cells, fold hashes, code hashes, settings and data checks. Push.
4. `score`: one-time marker `results/v16/scored/all.started` before any test or held-out prediction. All predictions (E7 and grouped
   out-of-fold, every arm) are saved before the single analysis.

The 15 official grouped refits reload features (about 2 min each). The cumulative US$20 cap stands (about US$5.5 spent at
registration).

## Amendment 1 (2026-12-16 17:00 UTC, author instruction; no v16 test or held-out result seen)

The author wrote: "it has to beat the papers, not our past solutions".

**Primary success criterion.** v16 must beat the three published probes on all three evaluations: HAM T2, PAD T3, and PAD
patient-disjoint.
- The probes are DermFM-Zero-Open (official linear probe), DermLIP ViT-B/16 and DermLIP PanDerm-B.
- The test is a positive difference and two-sided Holm p < 0.05 over these 9 cells.
- It uses the same paired cluster bootstrap (10,000 draws, seed 20261215; patients resampled within folds on grouped PAD).
- The analysis is `v16run.py papers`, run on the saved one-time predictions. Nothing is refitted and no setting changes.

**The 57-cell joint family (§4)** is still computed and reported, now as secondary: v16 against our own earlier solutions, with each
cell's verdict reported.

Timing: scoring started 16:53 UTC. When this amendment was written, the score log held only fit diagnostics (no accuracy, no
comparison), and no results file existed.

## Amendment 2 (2026-12-16 17:01 UTC, author instruction; still no v16 test or held-out result seen)

The author wrote: "treat v16 and the previous solution same rules".

**Same rule for every solution.** Amendment 1's rule is applied to each solution separately: beat DermFM-Zero-Open, DermLIP ViT-B/16
and DermLIP PanDerm-B on HAM T2, PAD T3 and PAD patient-disjoint. Each solution has its own Holm family over its 9 cells.

**Solutions with all three evaluations in this run** (each refitted on the same grouped folds): V16, V14, V13-A, G+L tuned, G+L @A
and G. v16's ablations and the shuffled control are also computed and labelled descriptive.

**Older versions** (v8, v8L, v9, v11 arms, other v13 / v14 controls) have E7 predictions only and no patient-disjoint run, so they
cannot qualify. Their 6 E7 cells are reported.

v14's and v13's earlier E7 families keep their original scope; this is the new common rule. It is an analysis-only change: no
refit, and no change to predictions, folds or settings.

## Amendment 3 (2026-12-16 17:05 UTC, author clarification; supersedes Amendments 1–2; still no v16 test or held-out result seen)

The author wrote: "v16 must succeed in what v14 failed in, while maintaining its successes".

v14 was judged by its own rules on HAM T2 and PAD T3:
- **Primary** (Holm-2): DermFM-Zero-Open. v14 beat it on HAM; on PAD it did not (0.811 vs 0.803, Holm p 0.60).
- **Thesis rule** (Holm-4): both DermLIP probes on HAM and PAD. v14 passed.

**v16 succeeds** only if, under the same families, it beats Open on HAM and PAD (Holm-2) and beats DermLIP ViT-B/16 and PanDerm-B on
HAM and PAD (Holm-4). All 6 cells must be beaten.

**Each previous solution** in this run (V14, V13-A, G+L tuned, G+L @A, G) gets the same rule.

**Not required, reported:**
- PAD patient-disjoint vs the three probes (Holm-3 within, descriptive). v14 was not judged on it.
- The §4 57-cell family vs our own solutions.

Analysis only (`v16run.py papers` on the saved one-time predictions).
