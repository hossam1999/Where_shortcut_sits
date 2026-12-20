# X1 exploratory follow-up — final report (2026-12-20)

**Status: exploratory throughout.** Every X1 result is marked "x". All X1 studies reuse evaluation data that A73 am. 17 had already
scored, so none supports a confirmatory, fresh-test or clinical-superiority claim. Nothing registered before X1 (hypotheses, arms,
grids, splits, endpoints, results) was changed or rescored. Registration: `AMENDMENT_X1.md` (frozen before any X1 fit or score) with
Addenda A (A9), B (P6) and C (B4), each frozen before the study's first fit. Dated log: `STATUS.md`. Generated tables:
`REPORT_TABLES.md` (rebuilt from committed aggregates by `x1_report.py`).

## 1. Registry

| study | registration | frozen choices | results commit | disposition |
|---|---|---|---|---|
| P1A — A3 / A4 attribution | b622aa4 (am. 18) | locked heads | 1e43584 | scored |
| P1B — triplet mechanism | b622aa4 | 583ce8c `choices_p1b.json` | 4517de3 | scored (PAD, BCN; HAM, CBDebug as extension) |
| P3 / A10 — imperfect inference masks | b622aa4 | locked heads | e674804 | scored |
| P2 / A9 — real dermoscopic hair (BCN) | b622aa4 (blocked) → 2cddd04 (Addendum A, author-supplied donors) | locked heads | d7a56b7 | scored |
| P4 / A11 — intermediate overlap | b622aa4 | locked heads | 323d008 | scored |
| P6 — cross-encoder generalisation | a8b8a5c (feasibility), f9c9665 (Addendum B), 654117b (implementation notes) | 50caaa5 `choices_p6.json` | 985fd57 | scored (7 cells) |
| P5 / B4 — multiclass training margin | 29bb9f8 (Addendum C) | τ and (α, C) frozen in preflight | 089e94a | scored; consistent-benefit rule not met |

Other X1 commits: 654117b (code, queue), c334d92 / ee6b827 / eac38e2 (A11 and P6 extraction, P6 set-builder fix), dbf71fd (Addendum C
time correction), d765582 (regeneration check, report generator, plots).

## 2. Reproducibility

- **Refits.** Every refit head reproduced its saved scored predictions within the registered tolerance (< 1e-9 for X1 heads; B4 PAD
  refit-vs-saved max |Δ| 8.5e-11 against the 1e-8 stop rule; `b4_parity.json`). P6 cached-feature checks max relative error ≤ 4.8e-4
  (tolerance 2e-3, Addendum B note 1).
- **Regeneration from saved predictions** (`x1.py regen`, no fit): every finished study's aggregate table was rebuilt from the private
  saved predictions and compared with the committed table (`regen_check.csv`): same shape, max |Δ| 0.0 and 0 text mismatches for P1A,
  P1B, A10, A9 and A11; P6 — see `regen_check.csv` (row added when the check finishes). B4 is a single deterministic stage whose
  parity is reported in `b4_parity.json`; it was not separately regenerated.
- **Statistics.** Paired grouped bootstrap, 10,000 draws, seed 20261215, shared draws across arms; Bonferroni-adjusted intervals for
  the frozen families.
- **Implementation incidents** (all before any affected score; `STATUS.md`): P6 extraction crash (open_clip fork clash; resumed in a
  fresh process, the resumed run overwrote the first process's cache-check rows in `p6_extraction_log.csv`); P6 scoring IndexError in
  the set builder (four-block assumption; fixed with `p6_sets`, verified identical to `stages.a8_sets` on PanDerm PAD); B4 preflight
  import path; a regeneration-checker bug (NaN ≠ NaN) fixed before the check was committed.

## 3. Results (headline; full tables in `REPORT_TABLES.md`)

Δ = worst-position reversed AUROC unless stated; [ ] = family-adjusted interval.

- **P1A.** A4 − A3 (primary, k = 2): PAD +0.123 [+0.092, +0.156], BCN +0.191 [+0.165, +0.222]. A4 − A4-noL: +0.128 (PAD), +0.156
  (BCN). A3 − A1: +0.062 [+0.005, +0.122] on PAD, −0.001 on BCN.
- **P1B.** C2 − C1 (balanced single view vs T0): +0.22 to +0.35 on all four datasets. C3 − C2 (T1 vs balanced single view): −0.003 to
  +0.005, interval includes 0 everywhere. C5 − C3 (T3 − T1): +0.009 [+0.003, +0.016] BCN, +0.010 [+0.005, +0.015] CBDebug, ≈ 0 on PAD
  and HAM. Joint robustness-specificity contrasts ≈ 0 except CBDebug (+0.013, +0.007).
- **A10.** A3, A4 and A7 change by ≤ 0.015 under ±5–10 % erosion / dilation, all intervals including 0 except A3 on BCN erosion
  (−0.004, −0.008). A1 on BCN loses under dilation: dil5 −0.016 [−0.026, −0.007], dil10 −0.030 [−0.048, −0.013]. T1 / T4 identical
  across perturbations (mask-independent controls).
- **A9 (BCN, real hair).** A3 − A1 −0.089 [−0.114, −0.066]; A4 − A1 −0.014 and A7 − A1 +0.010 (both include 0); T3 − T1 +0.008
  [+0.001, +0.015]; T4 − T2 +0.011 [+0.003, +0.020]; T4 − A4 +0.048 [+0.033, +0.066].
- **A11.** Inside-trained A1 falls steadily as disc–lesion overlap rises (BCN 0.849 → 0.705 → 0.614 → 0.546 → 0.450; PAD 0.841 →
  0.424). A4 and A7 degrade far less: [AUROC(0 %) − AUROC(100 %)] A4 − A1 −0.388 (PAD) / −0.384 (BCN), A7 − A1 −0.291 / −0.317.
  T1–T4 are flat (BCN T4 0.881–0.882); T3 − T1 and T4 − T2 ≈ 0. Placement coverage 100 %.
- **P6 (k = 28: 4 contrasts × 7 cells).** T1 − T0 positive in all 7 cells: +0.122 (BCN DermFM-Zero) to +0.571 (PAD ResNet-34). T1 −
  C2, T3 − T1 and T4 − T2 lie between −0.005 and +0.011, every interval including 0. PanDerm reference (am. 17 / P1B): T3 − T1 +0.009,
  T4 − T2 +0.006 on BCN.
- **B4 (primary k = 2, BACC, pp).** B4(τ) − CE(τ): PAD +0.47 [+0.04, +1.44]; HAM −0.34 [−0.98, 0.00]. Consistent-benefit rule: not
  met (HAM loses BACC and macro-F1, PAD gain < 1 pp). PAD B4(τ) − uniform-margin(τ) +0.38 [−0.10, +1.15]: the PAD gain is not
  distinguishable from the uniform-margin control. Square-root weighting: PAD BACC +2.5 pp but accuracy −2.9 pp; HAM accuracy −1.2 pp.

## 4. Cross-dataset summary

| finding | PAD | BCN | HAM | CBDebug | other encoders (P6) |
|---|---|---|---|---|---|
| Multi-view triplet (T1) beats T0 | yes | yes | yes | yes | yes, 7 / 7 cells |
| T1 beats a balanced single view (C2) | no | no | no | no | no, 0 / 7 |
| T3 / T4 add over T1 / T2 | no | T3 only (+0.009) | no | small (+0.010 / +0.005) | no, 0 / 14 |
| A4 beats A3 (attribution) | yes | yes | — | — | — |
| A4 / A7 protect against overlap vs A1 (A11) | yes | yes | — | — | — |
| Lesion-mask error hurts A3 / A4 / A7 | no | A3 slightly | — | — | — |
| B4 margin beats CE (τ-adjusted BACC) | +0.47 pp, = uniform control | — | −0.34 pp | — | — |

## 5. Negative findings

- The multi-view gain of T1 over T0 is matched by a single balanced view (C2) on every dataset and every encoder: view balance, not
  multi-view training, accounts for it on these heads.
- The small T3 / T4 gains seen with PanDerm on BCN do not reproduce with DINOv2, ResNet-34, DermLIP or DermFM-Zero.
- Under real hair (A9), A4 and A7 are no better than A1; A3 loses 0.089.
- A1 is sensitive to lesion-mask dilation on BCN (A10).
- B4 gives no consistent multiclass benefit: a PAD gain indistinguishable from the uniform-margin control and a HAM loss.
- Negative transfer: under reversal T0 is below chance in 3 of 9 P6 / reference cells (BCN DINOv2 0.460, BCN ResNet-34 0.383, PAD
  ResNet-34 0.267) and near chance (0.505–0.569) in four more; ResNet-34 on PAD has C2 (0.827) below C0 (0.889).

## 6. Claims supported (exploratory only)

1. On these cached-feature heads, the shortcut-robustness benefit of the triplet methods over T0 is consistent across four datasets
   and five encoders, and is matched by view balance alone (C2 ≈ T1).
2. The A4 attribution advantage over A3 (P1A) and A4 / A7's lower sensitivity to disc–lesion overlap (A11) hold on PAD and BCN.
3. Mask-based arms are robust to ±10 % lesion-mask error, except A1 under dilation on BCN.
4. B4 does not support a claim of multiclass benefit.

No claim is made of fresh-test, confirmatory, clinical or deployment superiority.

## 7. Limitations

- Every analysis reuses already-scored evaluation data; results are hypothesis-generating.
- Synthetic disc artifacts except A9; A9 uses 500 author-supplied hair masks (Mendeley j5ywpd2p27, CC BY 4.0) on BCN only.
- P6 encoders are frozen with linear-style heads; DermLIP and DermFM-Zero pretraining may include test images (flagged per row).
- B4 multiclass shortcut robustness is untested (no verified paired multiclass clean / inside / outside views); B4 is not regenerated
  separately from its parity checks.
- HAM CE-vs-BlockProbe test difference 2.3e-5 (no HAM stop rule; PAD parity ≤ 5.5e-9).
- Bonferroni within frozen families only; no correction across studies.
- The first P6 extraction process's cache-check rows were overwritten on resume (no `.stopped` markers; all cells passed on resume).

## 8. Cost

US$ (now − 1797341493 s) / 3600 × 0.1865. X1 started at about US$17.1; at completion of B4 (06:51 UTC) spend was US$21.1, within the
US$25 ceiling and reserve. The machine is kept running at the author's instruction; idle time continues to count against the ceiling
(see the final `STATUS.md` line for the figure at the time of the last commit).
