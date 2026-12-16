# v14 status

- 2026-12-16 15:46 UTC — registered (docs/PREREGISTRATION_V14.md, A72 am. 11). Prototype tests 8/8 pass; descriptive audit reproduces the brief's
  numbers. Group keys verified (PAD patient IDs 2,298 / 2,298). No v14 fit yet.

- 2026-12-16 15:57 UTC — author's decision: the PAD patient-disjoint check (v13 §6.5(a), v14 §5) runs only once a winning
  solution exists; it stays unrun until then.
- 2026-12-16 15:56–15:58 UTC — prepare re-run after a loader fix: the first run could not unpickle the v13 base (a class pickled under
  __main__); fixed by a class mapping; no result was used. Screen passed. HAM: β 0.18, 1 validation decision changed (+1). PAD:
  β 0.22, 4 changed (2 helped / 2 hurt). Most queries had fewer than 3 matched pairs. Frozen 866284a.
- 2026-12-16 15:59 UTC — scored once (35b535d).
  - **Primary (vs DermFM-Zero-Open): not beaten.** HAM +0.027, Holm p < 0.001; PAD 0.811 vs 0.803, +0.009, Holm p 0.60.
  - **Thesis rule (vs both DermLIP probes, Holm over 4): all four beaten.**
    - HAM: +0.071 / +0.039.
    - PAD: 0.811 (374 / 461) vs ViT-B/16 0.761, +0.050, Holm p 0.003; vs PanDerm-B 0.740, +0.072, Holm p < 0.001.
  - **Attribution (vs G+L tuned): not beaten.** HAM 0.000 (1,386 = 1,386); PAD −0.011 (the correction changed 10 PAD decisions:
    2 fixed, 7 broken).
  - The thesis-rule success is therefore owed to the v13 G+L base, not to the correction. That base had been seen on test before v14
    was designed (adaptive; disclosed in the registration).
  - Controls: unmatched retrieval PAD 0.818; views averaged 0.811.
  - Location not run (registered rule: needs primary and thesis rule both). Spend US$4.94.

- 2026-12-16 16:10 UTC — author: v14 is the winning solution so far; keep trying further versions. The PAD patient-disjoint check
  runs later (if later versions all fail, on v14).
