# P11-v7L machine — STATUS (A70)

Machine: Vast.ai RTX 5060 Ti 16 GB, 48 CPU, US$0.134/h; started 2026-12-10 ~11:40 UTC. Contract: A70
(`docs/PREREGISTRATION_REPLICATION.md`). DCSM is not re-run: its 10 committed final runs are the comparator.

## Decisions (in order)
1. 2026-12-10 11:45 UTC — branch `claude/festive-bohr-95evo5` @ `8fc1f43`. Read A62, A70, A21, REPLICATION_RESULTS P11,
   V7L_ENCODER_FOLLOWUP, kina SOURCE.md, p11_*.py, arm_v3/{armv3,armv4,armv7,armv7l}.py.
2. Environment: our `requirements.txt` in `.venv` (Python 3.12); `uv` needed `--index-strategy unsafe-best-match` because
   `tqdm==4.70.0` is not on the PyTorch index listed first (engineering only). DCSM's repo cloned at `f88bddb` to
   `/workspace/third_party/kina_calibration_upstream` (outside the repo, not committed); only `dataset.py`'s test rule (already
   ported verbatim as `p11_arms.table()`) and `model.py`'s `_build_encoder("medimageinsight")` + `dataset.MedImageInsightTransform`
   are used. Their MedImageInsight imports (einops, fvcore, tenacity, omegaconf, mup) are added to our env rather than building a
   second env (engineering only; the encoder code and weights are theirs, unchanged).
3. Encoder weights: `lion-ai/MedImageInsights` @ `8b332db` cloned to `/workspace/models/MedImageInsights`; SHA-256 checked
   against SOURCE.md before any feature (see Checks).
4. Data: Kaggle `ashery/chexpert`; only paths referenced by `csv_data/` (+ train.csv, valid.csv) extracted to
   `/workspace/data/chexpert` (outside the repo); archive deleted after extraction.
5. Implementation = `scripts/replication/p11_v7l.py` (stages check / rois / feats / fit / compare). Choices that A70 leaves to
   the implementation, fixed here before any feature:
   - Masked view = `armv3.mask_image` with the 512-px template resized (nearest) to the image's own size, outside = MEAN_RGB
     (identical to `p11_arms.masked`); ring view = `armv7.ring_zoom(image, template)` unchanged, at the image's own resolution.
     Both PIL views then go through DCSM's `MedImageInsightTransform(augment=False)`; D4 (`armv3.D4`) is applied to the
     transformed tensor and the 8 embeddings `encoder(x)` (= `model.encode_image`, as `model.py`) are averaged (as armv7).
     Features = [masked 1,024 ‖ ring 1,024] = 2,048-d, fp32.
   - Head = `armv4.fit(..., eraser="leace")` logic unchanged (support rule >= 3 per class x flag value, `armv4.leace`
     shrink 0.1, train-standardisation, `FastLR(C, wpow=1)`), except the C criterion: validation fairness score (harmonic mean
     of the two cross-group AUROCs, `p11_arms.fairness`) instead of mean(W-F1, BACC, AUROC), as A70 requires; grid = A21
     {0.001, 0.003, 0.01, 0.03, 0.1, 1, 10}; first maximum. Score = log-odds log p1 − log p0 (as the other v7L scripts).
   - Comparison: DCSM score = its committed fp16 logit (as `p11_gate_compare.py`; its logged AUROCs are re-asserted);
     `p11_gate_compare.crossed` (seed 20260918, 10,000); fairness = harmonic mean of the two AUROCs. "Fairness >= DCSM" uses
     DCSM's 10-run mean recomputed the same way (0.8243 committed; A70 quotes 0.824).

## Checks
- 11:56 UTC Kaggle `ashery/chexpert` downloaded (11.5 GB archive; 223,414 train + 234 valid JPEGs); `p11_extract_needed.py`
  extracted the 4,700 paths referenced by `csv_data/` (+ train.csv, valid.csv) to `/workspace/data/chexpert`; 0 missing; archive
  deleted. (Same archive layout as the A62 preflight.)
- `p11_v7l.py check` (`checks.json`): splits fit 2,307 / val 577 / test 50 aligned + 50 misaligned (pure: aligned = y0d0 25 +
  y1d1 25; misaligned = y0d1 25 + y1d0 25); 2,984 unique paths, all resolve; the 100 test paths, labels and Drain flags equal those
  of all 10 committed DCSM score files; DCSM's logged aligned / misaligned AUROCs re-computed from the committed logits (< 1e-5).
  SHA-256 of the four files listed in SOURCE.md (vision weights `5eeda63b…`, config, vocab, merges): all match.
  **PASS.**
- `p11_v7l.py rois` (`template_check.json`): template rebuilt with `p11_arms.rois` (unchanged) from 866 fit images: area
  fraction 0.389561 vs committed 0.389565 (Δ −4e−6, tolerance 0.005); core 0.298817 vs 0.298828. **PASS.**
- Encoder smoke test (constant grey image, no data): 480 × 480 input → 1,024-d, norm 1.0 (as SOURCE.md). torch 2.11.0+cu128 on
  the RTX 5060 Ti (cc 12.0).

- 11:59–12:59 UTC `p11_v7l.py feats`: 2,984 images × 2 views × 8 D4, fp32 (no half precision: would change the features, not an
  engineering-only change); 60.5 min wall time, GPU at 100 %. Features kept off the repository (`/workspace/data/p11_v7l`).
- 13:00 UTC `p11_v7l.py fit` (`frozen.json`): LEACE flag = Drain (support rule met); validation fairness by C: 0.001 → 0.828,
  0.003 → 0.824, 0.01 → 0.819, 0.03 → 0.807, 0.1 → 0.789, 1 → 0.770, 10 → 0.762. **Frozen C = 0.001 (lowest grid edge).** Test sets
  then scored once: aligned AUROC 0.746, misaligned 0.858 (`scores.csv.gz`).
- 13:00 UTC `p11_v7l.py compare` (`comparison.{json,md}`): Δ misaligned −0.027 [−0.080, +0.019], p 0.258; fairness 0.798 vs
  DCSM 0.824. **A70 verdict: not beaten.** Holm over 4 (reference): p_Holm 0.258, not beaten.
- Spend: ~1.4 h × US$0.134/h + ~11.5 GB download ≈ **US$0.21** (budget US$3).

## Questions for the report
1. Frozen C = 0.001 is at the lowest edge of the A21 grid (validation fairness falls monotonically with C), as arm d's choice in
   8 of 10 seeds was. A wider grid would be post hoc (A21); reported, not acted on.
2. Library versions differ from the A62 `kina` env (torch 2.11.0+cu128 vs 2.14.1+cu130, transformers 5.17.0 vs 5.20.2, timm 1.0.30
   vs 1.0.31) because the encoder was run in our env; weights and loader code are identical, but bit-level feature equality with
   DCSM's own features was not checked (DCSM is not re-run). Acceptable as engineering, or should this be verified?
3. Only the four files hashed in SOURCE.md were checked (all match); SOURCE.md records no hashes for other files of the clone.
4. Extraction had very high system CPU time (46 min sys vs 17 min user), probably thread oversubscription on 48 cores; it did
   not affect results, only speed.
