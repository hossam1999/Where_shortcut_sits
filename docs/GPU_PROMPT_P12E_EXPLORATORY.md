# Prompt: P12e — exploratory tier, up to 6 unstated details, descriptive only (A67)

Paste into the P12 machine (same session if it is still open; otherwise it re-reads everything from the repository).

```
New author decision: A67 (git pull --no-edit origin claude/festive-bohr-95evo5; read A63, A64, A65 + addendum, A66 and A67).
You are now the P12e machine. Eligibility = A66 exactly, except that up to 6 unstated details are allowed, each fixable before
any run by the A64 rule (code-base default, else the most common default; never by trying values). A detail with NO such default
(unlisted LLM-chosen concepts, hand-edited images, an unreleased split that cannot be rebuilt) makes a paper ineligible whatever
the count. Non-X-ray, artifact shortcut, table number, open data on this disk, no released training code, peer review and no
near-duplicates stay as A66.
1. Re-rank your P12d screen first (<= 1 h): list every candidate that failed A66 ONLY on the unstated-detail count, with each
   unstated detail and whether the A64 rule can fix it. Search anew only if none qualifies. Append to docs/CANDIDATE_SCREEN.md
   under "2026-12-03, P12e (A67)"; push. Nothing qualifies -> "P12e: no eligible target (A67)", push, report, stop.
2. Register the best (fewest unstated details, then A63 scorecard) as "A63-P12e (EXPLORATORY)": every unstated detail with the
   value and rule, unit tests, toy check, benchmark-check row; push BEFORE any download, build, run or score.
3. Implement in scripts/replication/p12e_<name>/ (README mapping every equation/setting to page/equation/table), test,
   benchmark-check, run (futility A59), then arms a-d, ERM and "ROI masking alone". EVERYTHING IS EXPLORATORY AND DESCRIPTIVE:
   report the gate but no verdict; wording "our exploratory re-implementation (N unstated details) reached / did not reach the
   published value"; no Holm verdict; never write "beaten". Section P12e in docs/REPLICATION_RESULTS.md.
Budget: what is left of US$8 (implementation and checks <= 8 h). Rules otherwise as the P12b prompt. Final report, then
"MACHINE DONE - safe to destroy" and stop.
```
