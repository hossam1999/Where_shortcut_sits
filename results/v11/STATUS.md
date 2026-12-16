# v11 status (append-only, UTC)

- 2026-12-16 13:45 — Registered (docs/PREREGISTRATION_V11.md, sha256 prefix 7085f7ad4c65; A72 am. 9). Seen before design: v8 / v8L T1–T5 +
  location, v9 T1–T3 + T5. No v10 / v11 / v12 score exists. G-block extraction verified against Derm1M's own pipeline (max |diff| 0.0),
  HAM sources byte-identical, PAD sources differ (E7 400 × 400 PNG vs P27 JPEG): T3 G from E7, sensitivity from P27. Extraction of G
  for bcn, ham, pad_e7, pad_p27 and the location renders running. Spend so far ≈ US$4.11.

- 2026-12-16 11:35 UTC — Correction: the times written in the preceding entries "12:00", "12:40", "13:00", "13:45" were estimates and
  are wrong; those entries were made between 11:15 and 11:35 UTC (see git commit times). Content and order unchanged.

- 2026-12-16 12:14 — Code 52574fa (head tests 12/12 pass, incl. equivalence with the author's prototype). Preflight on
  train / val rows only (no test prediction): every join for T1–T5, E2, E5 resolves by image key, finite, unique. Facts recorded:
  T3 test 461 images / 404 patients; the released DermFM-Zero PAD split shares 201 patients between train and test (natural overlap of
  the comparator's split; bootstrap clusters by patient; reported). P (PanDerm whole) for HAM / PAD / location tags comes from the v12
  extraction (pending; P+L unrun where missing). Development: A for α 1 / 0.5 / 2 in three processes (restarted 12:10 with 4 BLAS
  threads after the container's thread limit stopped one; no rows lost), controls follow. CPU quota 6.7 cores (nproc 56) is the
  bottleneck; head fits stay on the GPU.

- 2026-12-16 14:04 UTC — v11 scored once (53e3094). Primary (Holm over A's four reproduced T2 / T3 comparisons): **A failed**. T2 HAM: A 0.916 vs
  DermLIP ViT-B/16 0.851 (+0.065, beaten) and vs PanDerm-B 0.884 (+0.033, beaten). T3 PAD: A 0.764 vs ViT-B/16 0.761 (+0.002, 95 %
  −0.028 … +0.033, Holm p 0.94, not beaten) and vs PanDerm-B 0.740 (+0.024, −0.013 … +0.062, Holm p 0.48, not beaten). T1 descriptive
  +0.015 W-F1. T4 +0.028, T5 +0.041 W-F1 vs R0 (reported). No control reached 0.80 on T3 (best P+L 0.774). PAD validation accuracy of
  A had been 0.791 (344 images); test 0.764. v11 location tests stopped before their start marker (no location prediction computed),
  following the author's instruction not to keep failed lines running (as for v9, A72 am. 5). Per the author's brief, no further
  version is started from v11.
