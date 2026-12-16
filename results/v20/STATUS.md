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
- 2026-12-16 21:12 UTC — image-only search, round 2 (non-test rows only; nothing test-scored):
  - **DermFM-Zero tokens pooled inside the lesion mask** (blocks 15 / 18 / 21 / 24, 8 views; scripts/replication/v21/v21feat.py):
    - Alone: 1,471–1,489 / 1,837, matching v17 from a different representation.
    - Combined with v17: no gain (1,470–1,492).
  - **448-px input** (interpolated position embeddings, 8 views): alone 1,472–1,494; with v17, no gain.
  - **Hierarchical ACK / BCC / SCC specialist:** −32 to +10 vs v17 (results/v20/hierarchical_specialist_dev.txt).
  - **Best pairwise ensemble** of all saved development models: 1,494 (grouped) / 1,509 (E7-like), i.e. at most about +1 pt.
- **Error analysis** (development out-of-fold predictions):
  - 322 of v17's 348 grouped-CV errors are also made by the lesion-only model.
  - The shared errors concentrate in SCC: 108 / 154 wrong, mostly called BCC (72) or ACK (36). ACK ↔ BCC confusions add 117.
  - Errors are 3× more frequent on biopsied lesions (24.8 % vs 7.4 %).
  - The metadata model fixes 103 / 322.
- **Conclusion:** image-only PAD accuracy with DermFM-Zero, PanDerm-L and DermLIP features plateaus at about 81–82 %, whatever the
  representation (whole image, lesion-only, multi-layer, multi-scale, 448 px, fine-tuned). The limit is the keratinocyte-lesion
  cluster that clinicians also biopsy.
- Spend US$5.91.
