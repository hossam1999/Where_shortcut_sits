# v19 — v17 image features + clinical metadata (registration)

Drafted 2026-12-16 by the agent. The design and development were done on non-test rows only. **Registered 2026-12-16 19:27 UTC after the author's go-ahead** ("Do all of them and also search for better image only solution"): score v19
once, score the best image-only candidate separately (v18), and keep searching image-only. v19 changes the comparison class: an
image + clinical-metadata model against the papers' image-only linear probes.

## 0. Disclosure

- **Adaptive.** v19 was designed after the v8–v17 test results were seen.
- **Image-only route.** v17 (image only) failed only PAD vs DermFM-Zero-Open (376 vs 370 / 461). Further image-only development
  (multi-scale views, k-NN exemplar blend, PanDerm whole-image block) moved E7-like development accuracy by ≤ 1 point (see
  `results/v17/dev_log.csv`).
- **Comparison class.** The comparison is not like for like: v19 uses clinical metadata that the official probes do not use. Any win
  is reported as "image + metadata vs image-only linear probes", never as an image-only win.

## 1. Scientific basis

PAD-UFES-20 was released with clinical metadata collected at the visit. Fusing it with image features markedly improves
classification (Pacheco & Krohling 2020, *Data in Brief* / *Computers in Biology and Medicine*; MetaBlock, 2021). Lesion history
(grew, changed, bled, itched, hurt, elevation), size, age and body region carry diagnostic information that a photograph does not.
HAM10000 carries only age, sex and body site, for which smaller gains are expected and found.

## 2. Method (frozen)

- **Image blocks:** exactly v17 (blocks 15 / 18 / 21 + G, 8-view mean, + E7 L), with v17's settings.
  - PAD: α 0.5, C 1.
  - HAM: α 1, C 10.
- **Metadata block M** (weight 1, per-block standardisation and unit norm as for every block):
  - PAD: 21 fields of `metadata.csv`. Excluded: `diagnostic` (the label), `biopsed` (label-related) and the IDs. Categoricals are
    one-hot including missing; age, the two diameters and Fitzpatrick are numeric with a missing flag. 90 columns.
  - HAM: age (numeric + missing), sex and localization (one-hot). Excluded: `dx`, `dx_type`, `dataset`. 20 columns.
- **Fitting:** E7 training rows only.

## 3. Development evidence (non-test rows only)

| | Grouped CV / 1,837 | E7-like CV / 1,837 | PAD val / 344 | HAM val / 500 |
|---|---|---|---|---|
| Open (official probe, its own validation fold) | 1,392 | 1,410 | — | — |
| v17 (image only) | 1,476 | 1,479 | 282 | 467 |
| **v19 (v17 + M)** | **1,554** | **1,551** | **297** | **469** |
| v19 vs Open: fixes / breaks | 210 / 48 | 192 / 51 | — | — |

## 4. Scoring and decision

The scoring and decision are identical to v17, under the author's v16 Amendment 3 rule:
- Open on HAM and PAD (Holm-2) and both DermLIP probes on HAM and PAD (Holm-4); all 6 cells must be beaten.
- Unseen-patient PAD is reported.
- Paper predictions are those saved by the v16 run. The marker `results/v19/scored/all.started` is written before any test
  prediction.
