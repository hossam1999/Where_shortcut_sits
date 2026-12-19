# X1 exploratory follow-up — status (dated; append-only)

- 2026-12-19 09:45 UTC — Authorised by the author after the am. 17 completion commit 54328b86f495. Preflight and duplication audit:
  PREFLIGHT.md. Frozen design: AMENDMENT_X1.md, committed before any X1 fit or score. **Scores seen:** every am. 17 study (all of them
  scored and pushed); no X1 result exists. A9 is blocked (no validated artifact masks on this machine; no download), and B4 is
  deferred. Spend US$17.1; projected X1 total ≈ US$20.1 (≤ 20.7) incl. a US$1 reserve.
- 2026-12-19 09:06 UTC — X1 name lists (ids only): pad: test 329, disc-present 169 / 169, presence identical across positions True; bcn: test 6050, disc-present 4392 / 4392, presence identical across positions True
- 2026-12-19 09:20 UTC — Correction (appended): the 09:45 time above should read about 09:00 UTC; the PREFLIGHT check window was 08:57–09:05.
- 2026-12-19 09:20 UTC — The author supplied a hair-mask donor dataset (Mendeley j5ywpd2p27 v2, CC BY 4.0; 500 CC0 ISIC 2018 images with manual hair masks). It was downloaded once (444 MB, sha256 3516674e2527…) and extracted (data only; code not run). A9 is unblocked under AMENDMENT_X1 Addendum A, which was written before any A9 render, fit or score. Running now: A10 extraction (GPU) and X1-P1A (CPU).
- 2026-12-19 09:21 UTC — The author requested an exploratory cross-encoder study (P6). The feasibility assessment, cached-feature inventory, runtime and cost are in CROSS_ENCODER_FEASIBILITY.md (written before any P6 work). Nothing running was interrupted.
- 2026-12-19 09:35 UTC — A9 donor audit (label-free): {'donors': 500, 'id_in_bcn': 0, 'id_in_ham': 7, 'lesion_in_bcn': 0, 'phash_hamming_le8_to_bcn': 31, 'no_lesion_mask': 22, 'empty_hair': 12, 'window_hair_frac_lt_0.10': 84, 'geometry_mismatch_vs_isic2018': 22, 'mad_vs_isic2018_median': 1.3479334115982056, 'eligible': 389, 'bcn_images_hashed': 12413, 'window_hair_frac_eligible_median': 0.30315500685871055}
- 2026-12-19 09:38 UTC — The author approved P6 with local weights (DINOv2 ViT-L/14, ResNet-34 ImageNet, DermFM-Zero, DermLIP PanDerm-B) and B4 (CPU, ≤ 2 h, after the other studies). P6 was frozen as AMENDMENT_X1 Addendum B before any P6 work, and an appended correction to the cached-feature inventory was added to CROSS_ENCODER_FEASIBILITY.md. A9 donor audit (implementation notes):
  - The donor images are 512 × 512 resizes of the ISIC 2018 originals, so the ISIC 2018 lesion masks are resized to match with nearest-neighbour.
  - Strengthening check added: donor ↔ ISIC 2018 original mean |Δ| < 10/255. Median 1.35, max 5.85 among eligible donors.
  - Hair masks are binary {0, 255}.
  - Result: 389 / 500 donors eligible. Excluded: 7 ids in HAM, 31 with pHash Hamming ≤ 8 to a BCN image, 22 without an ISIC 2018 lesion mask, 12 with empty hair, 84 with a hair window fraction < 0.10 (categories overlap).
  - Two earlier attempts stopped on code errors before any output (a non-image file in the BCN folder; mask size mismatch).
- 2026-12-19 09:41 UTC — X1-P1A scored (x): 1416 rows (results/extensions/x1_followup/p1a_attribution.csv); A3 refits reproduce the A7 stage's saved A3 predictions (< 1e-9); units computed 12, reused 0.
- 2026-12-19 09:55 UTC — Implementation notes appended to AMENDMENT_X1 (P6 cache-check tolerance made fp16-relative; A9 fixed native window; A9 k = 8 kept as frozen; A11 placement may run in the GPU lane). All were written before any P6, A9 or A11 render, fit or score.
  - P1A was scored at 09:41 (exploratory). Primary A4 − A3 on worst-position reversed square AUROC: PAD +0.123 (adj. 97.5 % CI 0.092–0.157), BCN +0.191 (0.165–0.222).
- 2026-12-19 09:57 UTC — Correction (appended): the implementation-notes heading in AMENDMENT_X1 says "~10:05 UTC"; the notes were committed at 09:54 UTC (654117b). Their content is unchanged.
- 2026-12-19 10:41 UTC — FREEZE x1_p1b: choices_p1b.json (validation only) committed before any P1B test prediction (sha1 6e5b50f1853cbd7f851e47dadc1cbca3d0bc84fc).
- 2026-12-19 11:02 UTC — X1-P1B scored (x): 732 rows (results/extensions/x1_followup/p1b_mechanism.csv); units computed 36, reused 0.
- 2026-12-19 12:56 UTC — A10 extraction (GPU lane): perturbed-mask lesion views for PAD / BCN, 77834 image-views; invalid masks excluded 0 (results/extensions/x1_followup/a10_extraction_log.csv). Renders unchanged (registered geometry, checked).
- 2026-12-19 14:13 UTC — A9 extraction (GPU lane, label-free): {'recipients_disc_present_test': 4392, 'assigned': 4392, 'coverage': 1.0, 'donors_eligible': 389, 'donors_used': 389, 'recipients_per_donor_median': 11.0, 'recipients_per_donor_max': 22, 'instance_hair_px_median': 216.0}; render audit 0 changed pixels outside the window; no-change render identical; W + lesion features (private).
- 2026-12-19 14:13 UTC — X1-A10 scored (x): 1210 rows (a10_masks.csv, a10_mask_stats.csv); every refit head reproduced its scored predictions (< 1e-9); T1 / T4 controls identical by construction.
- 2026-12-19 14:24 UTC — A11 placement (label-free): [{'dataset': 'bcn', 'present': 4392, 'eligible': 4392, 'coverage': 1.0}, {'dataset': 'pad', 'present': 169, 'eligible': 169, 'coverage': 1.0}]
- 2026-12-19 16:10 UTC — X1-A9 scored (x): 416 rows (a9_real_artifact.csv); refit heads reproduced their scored predictions (< 1e-9); 0 disc-present test rows without a donor excluded.
