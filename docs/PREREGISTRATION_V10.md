# Pre-registration: v10 — lesion-gated attentive probe on frozen PanDerm-Large patch tokens

Registered 2026-12-16 on the P1 machine at the author's request ("register V10 … search for another novel solutions from papers or
from repos, or even you can invent a new solution"), **before any confirmation score of any arm exists** (v8 not yet frozen, v9 in
development; no T1–T5 or location score of v8, v8L, v9 or v10 has been computed or seen). Amendment line: A72 amendment 3 in
`docs/PREREGISTRATION_REPLICATION.md`. v10 is run whatever the outcome of v8 / v8L / v9 and is reported in full. No ensembling.

## Rationale (from the literature, fixed now)

PanDerm-Large is a masked-image-modelling ViT-L (representation reconstruction with a CLIP teacher; Yan et al., *Nature Medicine*
2025). For MIM encoders, information is spread over the patch tokens and a linear probe on pooled tokens understates the frozen
encoder; attentive probing (learned queries cross-attending over frozen patch tokens) recovers much of it (Psomas et al.,
"Attention, Please! Revisiting Attentive Probing Through the Lens of Efficiency", ICLR 2026, arXiv 2506.10178 — efficient probing,
EP). New element (ours): the lesion mask enters the probe as a learned, per-query attention bias on tokens inside the lesion, so the
probe can decide how much evidence to take from the lesion versus its surround (P1 / E2 showed where the evidence sits matters).

## Method (fixed now)

- **Features (frozen, extracted once per image):** PanDerm-Large, released weights, its LP transform; v7's two views [lesion-masked
  full frame ‖ ring_zoom]; for each view the 197 tokens (CLS + 196 patch tokens) averaged over the last 4 blocks after the final norm
  (v7's pooling, before the mean), stored in fp16; no dihedral averaging. Token lesion indicator: the view's lesion mask (the same
  mask transformed exactly like the image: ring_zoom crop for view 2) resized to the 14 × 14 patch grid, token inside if ≥ 50 % of
  its pixels are lesion; CLS counts as outside.
- **Probe (EP-style, multi-query cross-attention without key / value projections):** x_t = LayerNorm(token t) over both views'
  394 tokens; M learnable queries q_m ∈ R^1024; attention a_{m,t} = softmax_t(q_m · x_t / √1024 + e_view(t) + g · β_m · in_t) with
  a learnable per-view offset e and per-query lesion weight β_m (g ∈ {0, 1} = lesion gating off / on); o_m = Σ_t a_{m,t} x_t.
  Output feature = [o_1 ‖ … ‖ o_M ‖ v7 pooled vector of both views (CLS ‖ mean patch, 4096-d, the same tokens)] → dropout 0.1 →
  one linear layer to the classes. (The v7 vector makes the linear probe on v7's features a special case.)
- **Training:** unweighted cross-entropy; AdamW, lr 1e-3, weight decay 0.05; batch 256; at most 100 epochs, cosine decay, 3-epoch
  warm-up; seed 0; early stopping on the split's validation W-F1 (patience 10; best epoch kept). No augmentation, no TTA.
- **Development grid (4 configurations):** M ∈ {4, 16} × lesion gating g ∈ {off, on}, each fitted on BCN20000 rs0–rs4 training folds
  and scored on their validation folds only; selection by mean validation W-F1; ties within 0.002 → fewer queries, then gating off.
  Every configuration logged in `results/v10/dev_log.csv`. Frozen as `results/v10/frozen.json` + commit hash, pushed before any v10
  confirmation score. The development probes of the selected configuration score the BCN test folds once after freezing (T5).

## Confirmation (each test set scored once, after v10 is frozen)

Exactly v8's tests, comparators and code paths (`docs/PREREGISTRATION_V8.md`, Amendment 1): T1 (HAM10000 HAM_clean, W-F1 vs PanDerm's
probe), T2 / T3 (DermLIP HAM / PAD splits, accuracy vs both DermLIP probes) with **v10's own Holm family** ("beaten" = gate reproduced,
diff > 0, Holm p < 0.05; 95 % lesion- / patient-level intervals beside); T4 and T5 reported; location: the E2 protocol on the BCN
folds (reported) and the E5 PAD-UFES-20 re-run (v10 − PanDerm probe, inside reversed AUROC, patient-level 95 % interval; "beaten" if
above 0). v10 uses frozen features like the comparators' linear probes (a probe-vs-probe comparison, the head differing).

## Order, budget, conduct

v10 token extraction and development run in parallel with v8 / v9 where the GPU allows; confirmations in the order v8 / v8L, v9, v10,
each after its own freeze. Same US$20 cap (P1 + v8 + v9 + v10). No change after a v10 confirmation score exists; deviations are dated
STATUS lines and appended amendment lines stating whether any confirmation score had been seen.

## Amendment 1 (2026-12-16, author; no v10 token, fit or score exists; no confirmation score of any arm exists or has been seen)

**v10 becomes conditional.** It is developed and confirmed **only if v8 / v8L and v9 have failed**, where an arm has failed unless it
is "beaten" against **every** reproduced comparator of T1–T3 (PanDerm's probe on T1; both DermLIP probes on T2 and T3) in its own
confirmation. If v8, v8L or v9 succeeds by that rule, v10 is not run and this is reported. Because v10 would then be developed after
v8 / v9 confirmation scores exist, everything about v10 stays exactly as fixed above (features, probe, 4-configuration grid, BCN
validation-only selection, tests, comparators, Holm family); nothing may be adapted to those scores. The gatekeeping order
(v8 / v8L → v9 → v10) is disclosed with every v10 result. The v10 token extraction that had been started was stopped before it
wrote any output.
