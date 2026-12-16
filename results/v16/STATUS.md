# v16 status

- 2026-12-16 16:37 UTC — registered (docs/PREREGISTRATION_V16.md, A72 am. 13). Prototype tests 9/9 pass. Pre-registration data checks
  done (§1). No v16 fit yet.
- 2026-12-16 16:38 UTC — pilot (E7 PAD training rows only; 3 patient-grouped folds, seed 16; feasibility, not a gate):
  - Per fold: 107–114 repeated lesions, 63–68 informative patients and 102–105 pairs.
  - V16: 1,173 / 1,493 correct (78.57 %), macro-F1 0.735, log loss 0.605.
  - G+L: 1,169 / 1,493 (78.30 %), macro-F1 0.727, log loss 0.603.
  - 9 fixed, 5 broken. Fold accuracies: V16 vs G+L, see pilot.json.
  - Hyperparameters unchanged.
- 2026-12-16 16:52 UTC — **one-fold profile** (engineering, non-test rows only):
  - Setup: trained on the pilot's fold-0 training rows, selected on its held rows, predicted the 344 E7 validation rows.
  - Timing per grouped fold: official probes 338 s, v13 heads 72 s, v14 inner cross-fit 9 s, v16 + ablations 22 s. So about 7.5 min
    per fold and about 40 min for the 5 grouped folds.
  - All plumbing ran: official refits on a custom fold CSV, v13-A selection, v14 inner cross-fit, v16 ablations and shuffle.
  - Development correct counts on those 344 validation rows:
    - DermLIP ViT 251, PanDerm 239, Open 263;
    - G / GL / GL@A 263, V13-A 265, V14 266;
    - V16 265, consistency only 267, ranking only 263, shuffled 264.
  - Nothing is changed as a result.
- Roster check before freeze: 57 locked cells (HAM 24, PAD 25, PAD grouped 8). Every saved E7 prediction loads and aligns.
  - v10 and v12 have no T2 / T3 predictions at freeze, so they are outside the roster. Any v16 claim over them is blocked.
- 2026-12-16 17:00 UTC — **deviation note (author instruction: "it has to beat the papers, not our past solutions").**
  - The primary criterion is now the 9 paper cells (Holm-9); the 57-cell family is secondary (PREREGISTRATION_V16 Amendment 1;
    A72 am. 14).
  - No v16 test or held-out score had been seen: scoring is running and its log held only fit diagnostics.
  - Analysis only; predictions, folds and settings are unchanged.
- 2026-12-16 17:01 UTC — **deviation note 2 (author: "treat v16 and the previous solution same rules").**
  - The paper rule (Holm-9 per solution) is applied to V16, V14, V13-A, G+L, G+L @A and G, all refitted in this run's grouped folds.
  - Older E7-only versions cannot qualify.
  - No v16 test or held-out score seen. Analysis only.
- 2026-12-16 17:05 UTC — **deviation note 3 (author clarification: "v16 must succeed in what v14 failed in while maintaining its successes").**
  - The success rule is now Open on HAM + PAD (Holm-2) plus both DermLIP probes on HAM + PAD (Holm-4); all 6 cells required.
    It supersedes notes 1–2.
  - Patient-disjoint PAD is reported, not required.
  - No v16 test or held-out score seen; the score log shows only E7 HAM fit diagnostics.
- 2026-12-16 17:59 UTC — **v16 scored once. Verdict under the author's rule (Amendment 3): NOT MET, 5 / 6 cells.**
  - The push for papers.csv (74aabdb) carries an outdated "Amendment 1" commit message; its content follows Amendment 3.
  - Beaten:
    - HAM vs Open: 1,389 vs 1,346 / 1,503.
    - HAM vs DermLIP ViT and PanDerm.
    - PAD vs DermLIP ViT (377 vs 351) and PanDerm (377 vs 341).
  - **Not beaten: PAD vs Open**, 377 vs 370 / 461 (+1.5 pt, 95 % CI −1.5 to +4.6, Holm p 0.35). This is the cell v14 also failed.
  - No solution in this run meets the rule. V14, G+L, G+L @A and V16 each reach 5 / 6, all failing only PAD vs Open.
  - Unseen-patient PAD (reported): V16 1,801 / 2,298 vs Open 1,775 (p 0.10), DermLIP ViT 1,707 and PanDerm 1,657 (both beaten).
    G alone beats Open there (1,810 vs 1,775, p 0.009).
  - The 57-cell family vs our own solutions (secondary): 22 / 57.
  - Ablations (descriptive): PAD E7 plain G+L 379, consistency 378, ranking 376, both 377, shuffled 375.
    On unseen patients: 1,803 / 1,802 / 1,809 / 1,801 / 1,804. The new losses add nothing measurable.
  - Spend US$5.31.
