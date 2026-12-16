# v15 status

- 2026-12-16 16:13 UTC — registered (docs/PREREGISTRATION_V15.md, A72 am. 12). Prototype tests 9/9 pass. Smoke extraction on 40 PAD
  images passed (cached G reproduced exactly; repeatability 7e-7). Full PAD and then HAM extraction running (label-free). No fit yet.
- 2026-12-16 16:20 UTC — PAD features done (2,298; cached G reproduced exactly; 0 invalid crops). The G centre crop keeps 96.3 % of
  lesion pixels on average and cuts > 1 % in 31 % of training and validation images. 598 lesions touch the edge. 0.7 % of training
  pairs are identical.
- 2026-12-16 16:21 UTC — **PAD development pilot failed (screen 1).**
  - Base G+L: 275 / 344, macro-F1 0.739.
  - Best v15 setting (γ 0.5, C 1): 277 / 344 (+2), macro-F1 0.762, NLL 0.537 vs 0.544.
  - Other settings: 276 / 275 / 272.
  - The registered threshold of 279 was not met, so v15 stops: no training-fold check, no HAM development, no test use (registered
    stop rule). HAM extraction was stopped. Spend US$5.01.
