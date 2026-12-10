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
(filled in as they run)

## Questions for the report
(filled in as they arise)
