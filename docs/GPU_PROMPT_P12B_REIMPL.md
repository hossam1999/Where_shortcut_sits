# Prompt: P12b — one 2025+ strong-venue target, re-implemented from the paper if no code (A63 + A64)

Paste everything inside the code block into machine 4 (or any machine with the repository; check free disk first).

```
You are the P12b machine of my MSc thesis replication programme. Earlier items are finished; do not touch them. Your task: find
ONE published method we have never reproduced, under A64 (released code is NOT required: you may re-implement it from the
paper), register it, reproduce it and compare our arms with it. You run unattended: never wait for me; record every decision
in STATUS and continue; collect questions for the final report.

READ FIRST
1. git pull --no-edit origin claude/festive-bohr-95evo5. Read docs/PREREGISTRATION_REPLICATION.md sections 1-2, A38, A39, A45,
   A51, A59, A62, A63, A63-P12 (withdrawn) and A64 (A64 + A63 are your contract); docs/CANDIDATE_SCREEN.md (everything already
   screened: do not re-screen a row unless A64 changes its verdict, i.e. it was rejected ONLY for missing code);
   docs/AGENT_PROMPT_PAPER_MINING.md (thesis, scorecard, red flags); the P6b / P9 / P11 scripts in scripts/replication/.

PHASE 1 — SEARCH AND SCREEN (at most 3 h)
2. Eligible (A64): 2025 or later; strong venue only (MICCAI main, IPMI, MedIA, IEEE TMI, Nature family, npj Digit Med, Lancet
   Digit Health, NeurIPS, ICML, ICLR, CVPR, ICCV, ECCV, AAAI; no workshops, no preprints); shortcut / spurious-correlation /
   artifact mitigation on NON-X-ray medical images; a TABLE number with seeds or SD; open-licence data or data already here, fitting
   the free disk (check df); not excluded by A63. First re-check the rows of docs/CANDIDATE_SCREEN.md rejected only for missing
   code (e.g. Kuhn et al. ICCV 2025; Yang et al. CVPR 2026 Table 6), then search for new ones.
3. Without released training code, a paper is eligible only if it specifies the method fully (A64 list). Count the unstated
   details that could move the target; more than 3 -> not eligible. Prefer released code > partial code > paper only.
4. Append the screen (every paper, verdict, one-line reason; scorecard + specification checklist for eligible ones) to
   docs/CANDIDATE_SCREEN.md under "2026-12-03, P12b (A64)"; push. If nothing is eligible: "P12b: no eligible target (A64)", push,
   report, write "MACHINE 4 DONE - safe to destroy" and stop. That is a valid outcome.

PHASE 2 — REGISTER BEFORE ANYTHING ELSE
5. Write "A63-P12b" at the end of docs/PREREGISTRATION_REPLICATION.md: paper, venue, code (or "re-implementation from the paper"),
   target table / row / number(s), gate metric and tolerance (0.05, also 0.03), the full protocol as the paper states it, EVERY
   unstated detail with the value chosen and the A64 rule that chose it, the unit tests and toy check planned, the paper's baseline
   row used as the benchmark check, seeds, selection, test sets, arms (A45), ROI (A51), comparison and "beaten" (A63), futility
   (A59), budget left. Commit and PUSH before any P12b download, build, run or score. Never edit it after any P12b number is seen.

PHASE 3 — IMPLEMENT, CHECK, REPRODUCE, COMPARE
6. Code: their released code at the registered commit (third_party/<name>/, SOURCE.md, paths-only port.patch), or our
   re-implementation in scripts/replication/p12b_<name>/ with a README mapping every equation / setting to the paper (page,
   equation, table). Unit tests in tests/ and the toy check; record them in STATUS before training.
7. Preflight data checks (counts, labels, splits as the paper states). Benchmark check: the paper's baseline row with the same
   pipeline; if it misses by more than 0.05, report "not reproducible from the paper (benchmark check failed)" (A64) and run the
   comparison descriptively.
8. Method: first seed, futility check (A59), remaining seeds; each test set scored once per run; per-image scores saved. Gate;
   results/replication/<name>/gate.{json,md} with the A64 wording.
9. Arms a-d (information-matched per A45), ERM and "ROI masking alone"; formal comparison if the gate passed, else second-tier;
   results/replication/<name>/{arms,comparison}.{json,csv,md}; section P12b in docs/REPLICATION_RESULTS.md.

RULES
10. Budget US$8 for all of P12b (search, implementation, idle, runs; US$0.221/h on machine 4). Screening <= 3 h; implementation
    and checks <= 8 h, else stop and report. Spend and projection in STATUS; at US$8 stop, push, report.
11. Never change hyperparameters, seeds, metric, selection, test sets or tolerance beyond the registration; never tune an
    unstated detail by trying values. Report results whichever way they go. Speed: engineering only.
12. Disk: delete only rebuildable files; never earlier checkpoints, scores or logs.
13. Before every push: git pull --no-edit origin claude/festive-bohr-95evo5. Push to claude/festive-bohr-95evo5 only; no branches,
    no pull requests. Heartbeat in STATUS every 2 h, prefixed "P12b machine". Never commit images, datasets, features,
    checkpoints, weights or credentials. Never contact authors, post anywhere, or accept a licence on my behalf.
14. When everything is pushed: one report (screen summary, chosen target and why, code or re-implementation, unstated details,
    checks, gate, comparison, open questions, spend) and "MACHINE 4 DONE - safe to destroy" in STATUS. Then stop.
```
