# v23 status

- 2026-12-16 21:19 UTC — **v23 (mask-free image + clinical metadata) scored once: SUCCESS, 6 / 6 under the author's v14 rule.**
  - PAD T3: 407 / 461 (88.29 %) vs Open 370 (+8.0 pt, 46 fixed / 9 broken, 95 % CI +5.0 to +11.2, p < 1e-4); vs DermLIP ViT +12.2 and PanDerm +14.3.
  - HAM T2: 1,389 / 1,503 (92.42 %) vs Open +2.9 pt (77 / 34, CI +1.5 to +4.3), DermLIP ViT +7.3 and PanDerm +4.1; all p < 1e-4.
  - Unseen-patient PAD: 1,954 / 2,298 (85.03 %) vs Open +7.8 pt.
  - No lesion mask is needed at inference.
  - Spend US\$5.93.
