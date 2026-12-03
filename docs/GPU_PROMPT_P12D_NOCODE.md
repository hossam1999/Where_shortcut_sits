# Prompt: P12d — re-implementation targets only (no released code), A65 loosening, no near-duplicates (A66)

Paste into the P12 machine (same session; it has the P12b prompt and context). Check free disk first.

```
New author decision: A66 (git pull --no-edit origin claude/festive-bohr-95evo5 and read A63, A64, A65 + addendum, A66). You are
now the P12d machine. Follow the P12b prompt's phases and rules with A66's eligibility:
- ONLY papers WITHOUT released training code for the targeted table (re-implementation from the paper; a released model file or
  partial code may be used); all A65 loosening at once: no seeds/SD needed, 2024 or later, any peer-reviewed journal or main-track
  conference (no workshops, no preprints).
- NEVER loosened: non-X-ray; artifact / acquisition shortcut (not demographic); a TABLE number; open data that fit this disk;
  at most 3 unstated details that could move the target (count them explicitly per paper).
- EXCLUDE near-duplicates: a target re-using an earlier target's benchmark AND method family (P1-P11, withdrawn A63-P12 Bissoto
  2022, withdrawn A63-P12c pattern-CAV).
First re-screen the rows of docs/CANDIDATE_SCREEN.md rejected ONLY for missing code or for a rule A65 loosened (e.g. APDG, CBDebug,
ASM, Yang, AIRL, Boland, BIIGMA-Net), counting unstated details; then search new papers (dermoscopy, ultrasound, endoscopy,
histopathology, OCT, fundus, MRI/CT). Append the screen to docs/CANDIDATE_SCREEN.md under "2026-12-03, P12d (A66)" with the
unstated-detail count for every candidate. Register the best as "A63-P12d" (every unstated detail + the A64 rule that fixed it;
unit tests; toy check; benchmark-check row) and push BEFORE any download, build, run or score. Then implement in
scripts/replication/p12d_<name>/ (README mapping every equation/setting to page/equation/table), test, benchmark-check, reproduce
and compare exactly as the P12b prompt says, with the A64 wording. If nothing is eligible: "P12d: no eligible target (A66)", push,
report, "MACHINE DONE - safe to destroy", stop. Budget US$8 (screening <= 3 h, implementation and checks <= 8 h). Report as before.
```
