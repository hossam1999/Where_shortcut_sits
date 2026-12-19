# X1 exploratory follow-up — preflight and duplication audit (2026-12-19, before any X1 fit or score)

Author authorisation of 2026-12-19, received after the A73 am. 17 completion commit `54328b86f495`. Every X1 result is
**exploratory** (marked "x"). The X1 analyses reuse evaluation data that has already been scored, so there are no confirmatory,
fresh-test or clinical claims. Nothing registered before X1 is changed. The frozen design is in `AMENDMENT_X1.md`.

## P0. State verified at 08:57–09:40 UTC

| check | result |
|---|---|
| local / GitHub commit | both `54328b86f495` (`git ls-remote`); working tree clean |
| active workers | none (no run.py / pytest / CUDA process; GPU 0 %, 0 MiB); `run.lock` and `run_gpu.lock` free |
| cumulative spend (incl. idle) | US$17.05 at 08:57 (rate US$0.1865/h all-in, from the rental start); ceiling US$25 |
| free disk | 65 GB on the container disk (229 GB overlay); `/workspace` is **not** a persistent volume |
| completed-work checksums | `sha256sum -c` over the 442 files (checkpoints, markers, choices) recorded before the am. 17 recovery: all OK (08:20). Private hash list of all 1,923 derived artefacts (`artefact_hashes.csv`, sha1 `a3ac792d0f67`): 0 unreadable (08:12 inventory) |
| split definitions / grouping | unchanged, read only through the am. 17 loaders. PAD E5: 1 split, 329 test images (169 disc-present), patient groups. BCN E2: rs0–rs4 lesion-disjoint re-splits, test 1,202–1,226 per split (union 6,050; disc-present union 4,392), lesion groups. HAM: 1 split, lesion groups. CBDebug: splits 1–5, image within split |
| frozen settings | `choices_{a7,a8,a7_p3,a8_p3,p4_pad,p4_dlm}.json` and the A1–A6 locked settings (`data.locked`); reproduction of saved predictions is exact (< 1e-9) at the stage's thread count (A7 score: 6; A8 / A8-P3 / P4 selection: 4; STATUS 2026-12-19 04:35) |
| feature caches | PanDerm-L W (pdfeat) and lesion masked‖ring (v8feats) features for PAD / BCN / HAM / CBDebug, P4 variant features (square / neutral / no-change), P4 per-unit checkpoints: present, hashed, readable |
| private backup | **No off-box destination is authorised** (no volume, no authorised bucket; GitHub is not used for private material). Checksums are recorded; X1 writes only to new folders (`/workspace/data/extensions/x1_followup/`) and never overwrites a previous file |
| A9 donor data | see P2 below: **blocked** |

## Duplication audit

| proposed | already done | unanswered | reusable | new GPU | new CPU | est. wall / cost |
|---|---|---|---|---|---|---|
| **P1A** A3 / A4 attribution | Thesis ablation (`final/ablate.py`): A4 − A3 ("erasure") on the registered disc, reversed / clean, PAD / BCN / HAM / CBDebug. A7 stage: A1–A6 locked-setting refits accepted (|ΔAUROC| ≤ 0.005) with saved per-image predictions. P4: A1 / A4 / A7 / T1–T4 on square / neutral / no-change | A3 on the P4 variants (square, neutral, no-change); A4 with LEACE off at A4's own (α, C) (matched no-erasure) on PAD / BCN (done before only on flag-free Step 3 data); worst-position attribution | P4 A-/T-head checkpoints (A1, A4, A7, T1–T4 on every variant); A7-stage saved A3 / A4 predictions (references); P4 variant features | none | 24 head fits (A3 and A4-noLEACE: PAD 2 + BCN 10 units, ≈ 1 min each) | ≈ 1 h CPU, US$0.19 |
| **P1B** triplet mechanism | A8: T0–T4 (T1 − T0, T2 − T1, T3 − T1, T4 − T2, T4 − T3) on PAD / BCN / HAM / CBDebug | Whether T1's gain needs matched triplets or only decorrelated exposure: clean-only (C0), balanced single view (C2), triplicate exposure control (C7); joint robustness-vs-clean gain of the consistency penalty | A8 triplet features (all four datasets), saved T0–T4 per-image predictions | none | C0 / C2 / C7: 5 C values × (1 + 5 + 1 + 5 splits), λ = 0, no LEACE | ≈ 1.5–2.5 h CPU, US$0.4 |
| **P2 / A9** real-artifact transfer | R2 transplant (docs/PREREGISTRATION_REVIEW2.md, `scripts/run_transplant.py`): same real instance in / out of the ROI on ISIC 2019 hair (Wegley masks), thyroid / ovary calipers, capsule debris; DINOv2 / ERM / mask / inpaint / balanced / DFR | Frozen PanDerm A- / T-heads on real artifacts | — | — | — | **blocked**: no validated artifact pixel masks are on this machine. The Wegley et al. hair/ruler masks and `isic2019/prepared` were on an earlier machine; `audit/isic_hair` holds only 1 example panel per cell. The PAD smartphone images have no annotated natural artifacts, and the HAM / ISIC 2018 / derm7pt / CBDebug data here carry lesion masks only. Getting donors would need a download (not authorised). Disposition: documented, not run; no substitute |
| **P3 / A10** imperfect ROI masks | E5 (REPLICATION_SPEC): dilation margins for masking on ISIC / DINOv2. V7L_P1 E9 registered an erosion / dilation test for vF-img-PD; it was **dropped** before running (am. 2026-12-17) | Mask quality at inference for the frozen PanDerm A1 / A3 / A4 / A7 heads on PAD / BCN | frozen heads (refit exactly), registered disc renders (regenerated on the fly, bitwise = registered), saved T1 / T4 predictions (mask-independent controls) | lesion masked‖ring features: 5 perturbations × (clean 6,050 + inside 4,392 + outside 4,392) BCN + PAD 667 | refits of A1 / A3 / A4 / A7 (48 units) + scoring | GPU ≈ 3.6 h; CPU ≈ 1 h; US$0.7 |
| **P4 / A11** intermediate overlap | E1 overlap sweep (0 / 25 / 50 / 75 / 100 %, ISIC, DINOv2, ERM / masking / U-MtE); MedSigLIP sweeps | Frozen PanDerm A- and T-heads (incl. A8) across graded overlap on the same recipient, with matched neutral controls | registered inside (≥ 0.95) / outside (≤ 0.02) renders and features as the 100 % / 0 % endpoints; P4 neutral endpoints | W + lesion features: 3 levels × (disc, neutral) × present test rows (BCN 4,392, PAD 169) | placement search (geometry only) + refits / scoring | GPU ≈ 2 h; CPU ≈ 1.5 h; US$0.65 |
| **P5 / B4** minority class | B0–B2 (B1 68.06 % vs B2 65.24 % BACC); earlier threshold / reweighting attempts | — | — | — | — | **deferred** (default); revisited only if everything above is terminal and no duplication is found |

## Budget and schedule

- Projected X1 work ≈ 9–11 h wall time (GPU and CPU lanes in parallel), about US$2.0 (US$1.7–2.6 incl. idle gaps). The reserve is
  max(US$1, 15 %) = US$1.0, so the projected total is about **US$20.1 (≤ 20.7)** against the US$25 ceiling. Every stage re-checks the gate
  (spend + stage + other lane + reserve ≤ 25) before it starts.
- Order: P0 → amendment (frozen, pushed) → in parallel { CPU: P1A → P1B → A10 scoring → A11 scoring ; GPU: A10 extraction →
  A11 renders / extraction } → regeneration and report.
- Expected finish about 19:00–21:00 UTC on 2026-12-19. The machine then stays up, idle, until the author decides.
