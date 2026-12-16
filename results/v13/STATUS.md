# v13 status

- 2026-12-16 14:45 UTC — registered (docs/PREREGISTRATION_V13.md, A72 am. 10). Weights: HF revision 0bad5bb, sha256 83f498e3…. Parity check passed
  (pooled G vs official extractor max |Δ| 6.7e-6; tokens row-major). Extraction (label-free): PAD E7 U-Net masks (2,298, 0 empty);
  PAD local block on E7 pixels running; G + R for PAD and HAM running. No fit, no test output yet. Spend at registration US$4.7.

- 2026-12-16 15:01 UTC — Open-probe reference (official code, scored once): HAM 0.8955, PAD 0.8026, both exactly Table 7; gates reproduced.
- 2026-12-16 15:17 UTC — frozen (bf8c31d): 92 candidates, all converged, validation only. A: HAM α 1 C 100; PAD α 0.5 C 10.
  R valid: HAM 9,705 / 10,015, PAD 2,117 / 2,298, 0 fallback masks.
- 2026-12-16 15:21 UTC — T2/T3 scored once (4fb36f4). **Primary failed (V13_NOT_ALL_BEATEN).**
  - T2 HAM: A 0.931 beats ViT-B/16 0.851 (+0.080) and PanDerm-B 0.884 (+0.047).
  - T3 PAD: A 0.798 (368 / 461) beats PanDerm-B 0.740 (+0.059, Holm p 0.003), but **not ViT-B/16** 0.761: +0.037, 95 % −0.000 …
    +0.074, Holm p 0.054.
  - Attribution: A beats the Open probe on HAM (+0.035) but not on PAD (−0.004). A beats G+L tuned on HAM (+0.009, Holm p 0.04) but
    not on PAD (−0.024).
  - Controls on T3 (reported only; registered rule: no control may replace A): G 0.822, G+L tuned 0.822, G+R 0.820, A-shuffled
    0.811, G+L @A 0.807.
  - The contrast term R showed no benefit on PAD, and A-shuffled ≈ A, so there is no evidence that the lesion-to-skin location
    matters.
  - Location tests unrun (primary failed; registered rule).
- 2026-12-16 15:25 UTC — overlap sensitivity (19 flagged images excluded) gives the same conclusions (T3 A vs ViT-B/16 +0.037, p 0.059).
  - Disclosure: the first run of this analysis had a class-count bug that read HAM's 7 probability columns for PAD and produced
    NaN metrics. It was fixed (K from the labels) and re-run on the same saved predictions, with no new fit. The first marker is
    kept as overlap.started.bugged_run_1.
  - PAD patient-disjoint assessment and T1/T4/T5 not yet run. Spend US$4.83.

- 2026-12-16 15:57 UTC — author's decision: the PAD patient-disjoint check (v13 §6.5(a), v14 §5) runs only once a winning
  solution exists; it stays unrun until then.
