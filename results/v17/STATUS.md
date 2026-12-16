# v17 status

- 2026-12-16 18:37 UTC — registered (docs/PREREGISTRATION_V17.md). Features extracted; development on non-test rows (results/v17/dev_log.csv). No test prediction yet.
- 2026-12-16 18:39 UTC — **v17 scored once: NOT MET, 5 / 6** (same pattern as every earlier solution).
  - HAM 1,400 / 1,503 (93.15 %): beats Open (+3.6 pt), DermLIP ViT (+8.1) and PanDerm (+4.8).
  - PAD 376 / 461: beats DermLIP ViT (+5.4) and PanDerm (+7.6). **Not Open: 376 vs 370** (24 fixed / 18 broken, Holm p 0.42).
  - **Unseen-patient PAD (reported):**
    - v17 1,835 / 2,298 (79.85 %) vs Open 1,775 (+2.6 pt, 138 / 78, p 0.0002); also beats both DermLIP probes.
    - This is the best unseen-patient result of any version (v16 1,801; G 1,810).
  - Spend US$5.43.
- 2026-12-16 19:12 UTC — further development (non-test rows only; results/v17/dev_log_full.csv):
  - **E7-like image-level CV** (patients may cross folds, like E7). Open's official probe on these folds: 1,410 / 1,837; on grouped
    folds: 1,392.
  - **Image-only levers** add at most about 1 point over v17: k-NN exemplar blend, multi-scale views (224 / 224, 320 / 288),
    PanDerm whole-image block. Not test-scored.
  - **Clinical metadata** (PAD-UFES fields; HAM age, sex, site): v17 + M scores 1,554 / 1,551 vs Open 1,392 / 1,410 on identical
    training rows, and PAD val 297 vs 282.
  - Drafted as v19 (docs/PREREGISTRATION_V19.md). **Test use is held for the author**, because it changes the comparison class.
  - Spend US$5.54.
