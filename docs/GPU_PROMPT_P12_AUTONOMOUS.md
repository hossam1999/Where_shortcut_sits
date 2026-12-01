# Prompt: machine 4, P12 — find one new target, register it, reproduce it and compare (A63)

Paste everything inside the code block into machine 4 (after "P11 MACHINE DONE").

```
You are machine 4, now the P12 machine of my MSc thesis replication programme. P11 is finished; do not touch any earlier item.
Your task: find ONE published method we have never reproduced, register it, reproduce it and compare our arms with it, under
the rules the author fixed in A63. You run unattended: do not wait for me; record every decision in STATUS and continue; collect
questions for the final report.

READ FIRST
1. git pull --no-edit origin claude/festive-bohr-95evo5. Read docs/PREREGISTRATION_REPLICATION.md sections 1-2, A38, A39, A45,
   A51, A59, A62 and A63 (A63 is your contract), docs/CANDIDATE_SCREEN.md, docs/AGENT_PROMPT_PAPER_MINING.md (thesis summary,
   done / screened lists, hard requirements, red flags, scorecard), docs/REPLICATION_RESULTS.md (P6, P6b, P9, P11 sections) and
   the scripts of P6b / P9 / P11 (scripts/replication/) that you will adapt.

PHASE 1 — SEARCH AND SCREEN (at most 3 h of machine time)
2. Search as AGENT_PROMPT_PAPER_MINING.md describes. Apply A63's eligibility rules strictly: peer-reviewed 2022-2026, medical
   images, released training code for the targeted table, a TABLE number with seeds/SD, data already on this machine or under an
   open licence with no new agreement for me (no PhysioNet, no data-use committees, no Kaggle competitions, no purchases), fits
   in the free disk (check df), 5 seeds within the budget, not in any excluded list, and no public independent reproduction
   (check ML Reproducibility Challenge / ReScience, GitHub issues and forks). Prefer benchmarks whose data are already here
   (ISIC / Bissoto trap sets, the CheXpert drain subset) and methods relevant to where the artifact sits relative to the ROI.
3. For each candidate: open the paper and the code; check the red flags (paper vs code, missing scripts, figure-only numbers,
   label-dependent preprocessing, shared caches, missing annotations, reproduction complaints). Do not cite a paper you have not
   opened; mark anything unverified as UNVERIFIED.
4. Append the full screen (every paper with its verdict and one-line reason, scorecard for eligible ones) to
   docs/CANDIDATE_SCREEN.md under "2026-12-01, P12 (machine 4, A63)"; commit and push. If NO candidate meets every rule: write
   "P12: no eligible target (A63)", push, report, write "MACHINE 4 DONE - safe to destroy" and stop. That is a valid outcome.

PHASE 2 — REGISTER BEFORE ANYTHING ELSE
5. Write the registration "A63-P12" at the end of docs/PREREGISTRATION_REPLICATION.md: paper, venue, code URL and commit; the
   target table, row and number(s); gate metric and tolerance (0.05, also vs 0.03); protocol as the paper states it (paper wins
   over code unless the paper names the code version), every hyperparameter, seeds (5 unless the paper states otherwise);
   selection rule; test sets; the information-matched arms (A45); the label-independent ROI (A51 rule); the comparison and the
   "beaten" rule exactly as A63; futility (A59); budget left. Commit and PUSH it BEFORE any P12 download, environment build, run
   or score. Never edit it after any P12 number is seen; corrections are new dated amendments with a disclosure.

PHASE 3 — REPRODUCE, GATE, COMPARE
6. Clone their code at the registered commit into third_party/<name>/ upstream (not committed); SOURCE.md and a paths-only
   port.patch. Preflight data checks (counts, labels, split sizes as the paper states); any failure stops P12 with a report.
7. Competitor: first seed, futility check, then the remaining seeds; each test set scored once per run; per-image scores saved.
   Gate per A63-P12; results/replication/<name>/gate.{json,md}.
8. Arms a-d as registered (adapting the P6b / P9 / P11 scripts), plus ERM and "ROI masking alone"; formal comparison if the gate
   passes, second-tier otherwise; results/replication/<name>/{arms,comparison}.{json,csv,md}; section P12 in
   docs/REPLICATION_RESULTS.md.

RULES
9. Budget: US$5 for all of P12 including search and idle time (US$0.221/h, about 22 h). Keep spend and a projection in STATUS;
   at US$5 stop, push and report.
10. Never change hyperparameters, seeds, metric, selection, test sets or tolerance beyond the registration. Report results
    whichever way they go. Speed: engineering only (workers, pinned memory, prefetching); no mixed precision or batch changes
    unless the competitor's own released code uses them for its own runs.
11. Disk: delete only rebuildable files (zips after unzipping, caches); never P6b / P11 checkpoints, scores or logs.
12. Before every push: git pull --no-edit origin claude/festive-bohr-95evo5. Push to claude/festive-bohr-95evo5 only; no new
    branches, no pull requests. Heartbeat in STATUS every 2 h, prefixed "P12 machine". Never commit images, datasets, features,
    checkpoints, weights or credentials (your Kaggle token stays in ~/.kaggle and is never printed).
13. Never contact authors, never post anywhere, never accept a licence or terms on my behalf.
14. When everything is pushed: one report to me (screen summary, chosen target and why, registration commit, gate, comparison,
    open questions, spend) and "MACHINE 4 DONE - safe to destroy" in STATUS. Then stop.
```
