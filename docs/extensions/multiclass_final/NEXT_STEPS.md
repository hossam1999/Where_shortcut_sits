# Next steps

1. ~~T4-LP~~ done: screen failed, T4-9 retained. (Was: authorized, budget ceiling raised to US$26): register (code and data hashes, sealed T4-9 (C, λ), controls, gates,
   duplicate-exclusion rule, both MILK routes) before fitting; Stage 1 validation screen (15 fits: plain, presence, location ×
   rs0–rs4); Stage 2 single paired BCN evaluation only if the screen passes; adopt T4-LP only if `rule.decide` passes every
   criterion, otherwise retain T4-9 permanently. No further candidates.
2. ~~MILK10k design decision~~ resolved by the author: registered MILK-T4 design governs (addendum A1). (Was: the registered MILK-T4-20261220-v1 design (per-image fits averaged per
   lesion, MONET hair/gel/pen training flags, grid selection) conflicts with the T4-LP package's paired-view design (clinical +
   dermoscopic concatenation, disc views on dermoscopic images only, fixed C = 3, λ = 0.01, global temperature). One design must be
   chosen before any MILK fit.
3. **MILK10k:** transfer the single selected method; out-of-fold development estimate with one global temperature; refit on all
   5,240 labelled lesions; predict 479 blind lesions once; private CSV; **no submission without the author's approval**.
4. **Manuscript:** report multiclass results as exploratory on reused data, with the released-split leakage caveat and the
   lesion-disjoint wF1 tie; keep binary robustness claims separate; a nine-class reversal test would be needed for any
   multiclass robustness claim.
5. **Backup:** complete the author's pull of both private archives and confirm the checksums.
