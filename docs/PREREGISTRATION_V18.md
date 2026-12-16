# v18 — v17 + exemplar k-NN vote (image only) (registration)

Registered 2026-12-16 after the author's instruction "Do all of them and also search for better image only solution". This is the
best image-only candidate from the v17 development, scored separately from v19 (image + metadata). Developed on non-test rows only.

## 0. Disclosure

- **Adaptive.** v18 was designed after the v8–v17 and v19 test results were seen. v19's result was known when this was registered,
  but v18 was chosen from development data before then. All configurations are in `results/v17/dev_log_full.csv`.
- **Development forecast.** Gains over v17 are about 1 point in E7-like development. On the 461 PAD test images that forecasts a
  borderline result against Open; this is stated before scoring.

## 1. Scientific basis

A linear head generalises across lesions. An exemplar (nearest-neighbour) memory captures near-identical training views of the same
lesion; in E7, 108 / 461 PAD test images belong to a lesion also photographed in training. Blending a parametric classifier with a
k-NN vote over the same embedding is a standard complement (e.g. Wu et al., 2018; the k-NN protocol for self-supervised ViTs).

## 2. Method (frozen)

- **Base:** v17's blocks (blocks 15 / 18 / 21 + G, 8-view mean, + E7 L) and BlockProbe head.
  - PAD: α 0.5, **C 3** (best E7-like development CV, 1,500 / 1,837).
  - HAM: α 1, C 10.
- **k-NN vote:** cosine similarity on the probe's standardised, unit-norm, weighted block features (training rows only). Top 20
  neighbours, weights exp(s / 0.07), class-normalised vote.
- **Output:** 0.6 · probe + 0.4 · vote.

Development (non-test rows only):

| | PAD E7-like CV / 1,837 | PAD grouped CV / 1,837 | HAM val / 500 | vs Open on identical rows (E7-like) |
|---|---|---|---|---|
| v18 | 1,500 | 1,477 | 466 | +75 (126 fixed / 51 broken) |
| v17 | 1,483 | 1,489 | 467 | +69 |

## 3. Scoring and decision

Identical to v17 and v19: the author's v14 rule (Open on HAM and PAD, Holm-2; both DermLIP probes on HAM and PAD, Holm-4; all 6
required). Unseen-patient PAD is reported. Paper predictions are those saved by the v16 run. The marker `results/v18/scored/all.started`
is written first.
