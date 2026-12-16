# v20 (image-only search after v18) — development only, no test use

- 2026-12-16 19:57 UTC — every image-only lever tried after v18, on non-test rows only. None beat v17 / v18 in development, so
  none was registered or test-scored.
  - **Partial fine-tuning** of DermFM-Zero (last 4 or 8 blocks + norm + head; augmentation; 8-view averaging; 12 epochs, 3 seeds):
    E7 PAD val 277–285 / 344, vs v17 frozen 282 (C 1) / 288 (C 3). Results in results/v20/finetune_dev.csv.
  - **Fine-tuned + v17 probability ensemble:** 276–284 / 344.
  - **PanDerm-Large** (D4-averaged, 4 pooled vectors):
    - Alone: 1,402–1,421 / 1,837 in CV.
    - Added to v17: 1,475–1,489, vs v17 alone 1,483–1,489 (grouped and E7-like CV).
  - Earlier in this search (results/v17/dev_log_full.csv): multi-scale views, k-NN exemplar blend, PanDerm whole-image block. Each
    changed CV by ≤ 1 pt.
- **Conclusion:** image-only PAD accuracy with these backbones plateaus at about 82 % on E7 (v18: 379 / 461 vs Open 370, p 0.23).
  Significance at n = 461 needs about 383–385.
- Spend US$5.68.
