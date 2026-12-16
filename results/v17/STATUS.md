# v17 status

- 2026-12-16 18:37 UTC — registered (docs/PREREGISTRATION_V17.md). Features extracted; development on non-test rows (results/v17/dev_log.csv). No test prediction yet.
- 2026-12-16 18:39 UTC — **v17 scored once: NOT MET, 5 / 6** (same pattern as every earlier solution).
  - HAM 1,400 / 1,503 (93.15 %): beats Open (+3.6 pt), DermLIP ViT (+8.1) and PanDerm (+4.8).
  - PAD 376 / 461: beats DermLIP ViT (+5.4) and PanDerm (+7.6). **Not Open: 376 vs 370** (24 fixed / 18 broken, Holm p 0.42).
  - **Unseen-patient PAD (reported):**
    - v17 1,835 / 2,298 (79.85 %) vs Open 1,775 (+2.6 pt, 138 / 78, p 0.0002); also beats both DermLIP probes.
    - This is the best unseen-patient result of any version (v16 1,801; G 1,810).
  - Spend US$5.43.
