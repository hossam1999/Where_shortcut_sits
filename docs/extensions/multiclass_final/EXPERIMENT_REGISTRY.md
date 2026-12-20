# Experiment registry (post-X3, 2026-12-20)

"Registered" = written, hashed and locked before the stage it governs. "Retrospective" = written afterwards (this folder's
summaries are retrospective documentation of registered studies). Registrations are reproduced verbatim (paths replaced by
`<WORKSPACE>/`) in [registrations/](registrations/).

| ID | Registration file | Code | Aggregate results | What was fixed before scoring | Deviations / corrections |
|---|---|---|---|---|---|
| T4B-20261220-v1 | [T4B_REGISTRATION.md](registrations/T4B_REGISTRATION.md), brief [T4B_BRIEF_as_supplied.md](registrations/T4B_BRIEF_as_supplied.md), report [T4B_REPORT.md](registrations/T4B_REPORT.md) | `scripts/extensions/multiclass_final/t4_kit/` (kit code fingerprint `ab951ebe…f89`, 11/11 tests) | `results/extensions/multiclass_final/t4b/` | kit, grid λ∈{0.01,0.1}×C∈{0.3,3,30}, selection by validation wF1, inputs hashed, states sealed | none affecting results; one timing note corrected in the log |
| T4LS-20261220-v1 | [T4LS_REGISTRATION.md](registrations/T4LS_REGISTRATION.md) | `…/t4ls/` (2/2 tests) | `…/t4ls/` (eval, audit, seal, choices, chronology) | same method and grid per re-split, metrics, crossed bootstrap 10,000 (seed 20261220), comparators = existing E1 R0/R7 predictions | audit ran concurrently with rs0 development; trial filenames truncate C (JSON exact); **Correction A**: first scoring crashed before writing (object dtype), rescored with the same seal under new markers |
| T4B9-20261220-v1 | [T4B9_REGISTRATION.md](registrations/T4B9_REGISTRATION.md) | `…/t4b9/` | `…/t4b9/` | one change (class-balance power p∈{0,0.5,1}), selection max mean(val wF1, val BACC), primary T4-9b − PanDerm wF1 95 % per evaluation | **post hoc**: motivated by T4LS test results; **Correction A**: dev restarted (thread contention), validation only |
| Decision pilot (unnamed, 2026-12-20) | [DECISION_PILOT_PROTOCOL_FROZEN.md](registrations/DECISION_PILOT_PROTOCOL_FROZEN.md), kit README [as supplied](registrations/DECISION_PILOT_README_as_supplied.md), log [DECISION_PILOT_LOG.md](registrations/DECISION_PILOT_LOG.md) | `…/decision_pilot/kit/` (unchanged, 6/6 tests), `…/decision_pilot/runner/` | `…/decision_pilot/` | rule, thresholds, folds; protocol frozen before outputs; author-approved exception: R0/R7 refits train→validation only | first attempt stopped at feasibility (no validation probabilities for R0/R7); resumed after the author's exception |
| MILK-T4-20261220-v1 | [MILK10K_REGISTRATION.md](registrations/MILK10K_REGISTRATION.md), [MILK10K_PLAN.md](registrations/MILK10K_PLAN.md) | `…/milk10k/` (3/3 tests) | `…/milk10k/chronology.jsonl` | design registered before any fit | conflicts with the T4-LP package's MILK design (reported to the author; resolution pending) |
| T4-LP (proposal) | [T4LP_START_HERE_as_supplied.md](registrations/T4LP_START_HERE_as_supplied.md), [T4LP_METHOD_as_supplied.md](registrations/T4LP_METHOD_as_supplied.md) | `…/t4_lp/` (as supplied; hashes match `SHA256SUMS.txt`; 10/10 tests) | none | not yet registered by the agent | — |

Earlier registrations that remain untouched: `docs/PREREGISTRATION_FINAL.md` (unrelated September registration),
`docs/extensions/a7_a8_pad/PROTOCOL.md`, all X1–X3 documents.
| T4LP-20261220-v1 | [T4LP_REGISTRATION.md](registrations/T4LP_REGISTRATION.md) | `…/t4_lp/t4lp.py` | `…/t4lp/` | package rules, sealed (C, λ), duplicate rule, gates | screen FAILED; closed |
| T4Z-20261220-v1 | [T4Z_REGISTRATION.md](registrations/T4Z_REGISTRATION.md) | `…/t4z/t4z.py` | `…/t4z/` | input, grid, selection, evaluator, pass rule; adaptive (post v8/v11) | PASSED |
| MILK A1 (a–e) | [MILK10K_ADDENDUM_A1.md](registrations/MILK10K_ADDENDUM_A1.md) | `…/milk10k/milk_a1.py`, `milk_z.py` | `…/milk10k/` | route rule, budget, audit; route Z after T4-9-Z passed | running |
