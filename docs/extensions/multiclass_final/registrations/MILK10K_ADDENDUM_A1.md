# MILK-T4-20261220-v1 — Addendum A1 (dated 2026-12-20, written before any T4-LP comparative output)

Append-only addendum to the frozen registration (REGISTRATION.md sha 2ffa0435…, milk.py sha 28ec61c7…; neither file is changed).
Author decision (2026-12-20): **MILK-T4-20261220-v1 remains the governing MILK10k design.** The T4-LP package's paired-view MILK
design (concatenated modalities, fixed C/λ, temperature) is **not** used. Code: `milk_a1.py` (imports milk.py unchanged; sha below).

## 1. Budget and deadline
- Cost ceiling in milk.py (US$25) is superseded by the author's authorization: cumulative US$26 including the US$1 reserve
  (`milk_a1.py` sets `M.CAP = 26.0`; the gate formula spend + forecast + max(1, 15 %) ≤ CAP is unchanged, so the reserve is kept).
- The registered deadline END = 2026-12-20 22:00 UTC is **unchanged**. An extension requires the author's authorization and would be
  recorded here as a dated section; until then every stage gate enforces 22:00 UTC (a gate failure is a feasibility block).
- The MILK fallback cost (≈ US$0.23 with contingency) is protected before any further BCN stage.

## 2. Route selection (decided mechanically by T4LP-20261220-v1)
- **Route A — T4-LP passes every promotion criterion (`rule.decide` all true):** transfer T4-LP into the registered T4-11
  implementation: after the registered within-class LEACE and block scaling, append the package's local-prototype block in
  **location** mode (`local_map.fit_from_t4` → `extend(x, state, "location")`), fitted **only on each fold's training rows** (and on all
  training rows for the final model), using the feasible training triplets of both modalities, groups = lesion IDs joined by confirmed
  exact-duplicate links (identical image bytes), package parameters unchanged (M = 128, K = 32, split halves 16 / 16, as coded).
  Per-image training design, grid, folds, selection, lesion averaging and encoding unchanged. Outputs in `milk10k_v1/route_a/`.
- **Route B — T4-LP fails any scientific criterion (or the Stage 1 screen):** T4-9 retained permanently; milk.py's T4-11 unchanged.
- A feasibility block or integrity fault in T4-LP is reported; it is not a scientific pass. No further candidates in either route.

## 3. Preserved for both routes (from the registration)
Both clinical and dermoscopic images; feasible training triplets for both modalities; within-class LEACE on disc presence plus the
eligible MONET hair / gel / pen flags (≥ 0.5; eligibility rule as registered); grid λ ∈ {0.01, 0.1} × C ∈ {0.3, 3, 30}; five
lesion-grouped StratifiedGroupKFold folds (random_state 0); selection by mean fold macro F1 (ties → smaller λ, C); lesion probability
= mean softmax over its two images; registered single-positive encoding (argmax → max(p, 0.5), others → min(p, 0.499)); official
macro F1 at 0.5; 10,000 lesion bootstrap draws (seed 20261220) of the OOF score; raw OOF and test probabilities kept privately.
Not introduced: concatenated modalities, temperature tuning, alternative encodings, ensembles, new candidate searches.

## 4. Added, descriptive only (no effect on selection)
- `audit` (model-blind, before any fit): SHA-256 of all 11,438 images; exact-duplicate groups (by partition); eleven classes present in
  every training fold (stop for a documented design decision if not); lesions per class and per fold (rare-class support);
  cross-dataset overlap with BCN20000 (ISIC identifiers, identical bytes, PanDerm-L feature cosine ≥ 0.99) and HAM10000 (cosine ≥ 0.99).
  Cosine matches are candidates, not confirmed duplicates; encoder pretraining exposure cannot be excluded.
- `report` after selection: per-class F1, recall, precision, support and predicted counts of the selected setting (OOF), lesions with
  zero or several positives.

## 5. Preserved inputs (hashes verified against the private backup manifest before use)
masks224.npz 0c1f9ebf…, place.pkl ff4fce05…, table.csv ab54fbd2…, pd/milk_clean.npz c175d630… — kept; `feat` skips the existing clean
features and renders only the inside / outside views of the 9,953 feasible training images.

## 6. Order of operations
feat and audit (route-independent; started 19:48 UTC with only the A1 ceiling change) → T4-LP Stage 1 (→ Stage 2 if it passes) →
route fixed → dev folds 0–4 → select → report → final (state sealed) → predict 479 blind lesions once → private CSV validated and read
back. **No submission**; the author uploads personally.

## Hashes
93a29e7b6d13dfee79862208b8f43ecb27e989fd80f547c942c917c53a5eff1e  milk10k_v1/milk_a1.py
28ec61c789e1f06130e00396831926dc1f60a641011c68eb6c57f4ea04d31aef  milk10k_v1/milk.py
2ffa04359476935c714feb619495fe78efa9bdb1c08647cf29520ecefbf56a72  data/extensions/milk10k_v1_record/REGISTRATION.md
f8a00a6681543649467d67b6cc0b002c96aec6e51d088240071c1710a78a583c  t4lp_v1/local_map.py

## Amendment A1-b (2026-12-20 21:10:32 UTC) — deadline extension authorized by the author
After Correction A1-a (BLAS over-subscription; no result produced), the registered END (2026-12-20 22:00 UTC) became infeasible for the
remaining stages. The author authorized extending it to **2026-12-21 00:00 UTC** (cost ceiling US$26 incl. US$1 reserve unchanged).
Applied as END_EXTENSION in milk_a1.py (only that line changes). The five running route-B dev jobs (started 20:59, no fit completed
or scored) are stopped and relaunched once so their gates use the new deadline; their markers are moved intact to attempt2_deadline/.

## Amendment A1-d (2026-12-20 22:09:03 UTC) — route Z (author instruction: if T4-9-Z passes, test MILK10k on it)
T4Z-20261220-v1 passed its registered rule (eval sha in the T4Z record). Route Z replaces route B: the registered T4-11 design with
one input change — the four PanDerm-L whole-image blocks plus the PanDerm-L ring-zoom view (armv7.ring_zoom crop of the MILK
masks224 lesion box, CLS || mean of the last four blocks, D4 mean), as two extra blocks; training disc renders (place.pkl, P27.render)
zoomed with the same rule. Within-class LEACE (disc + eligible MONET flags) on all six blocks; grid, five folds, selection, lesion
averaging, single-positive encoding, macro F1, 10,000 lesion bootstrap, per-class report and private raw probabilities unchanged.
Code  (wraps milk_a1.py / milk.py; outputs in route_z/). Route B processes stay paused as the integrity fallback only.
The deadline (00:00 UTC) is insufficient for route Z; an extension is requested from the author before the fold stage.
