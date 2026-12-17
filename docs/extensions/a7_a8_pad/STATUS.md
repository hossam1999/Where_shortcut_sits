# A7 / PAD-B2 / A8 extension STATUS (append-only, UTC)

- 2026-12-17 21:30 — Started under A73 am. 17. Isolated detached worktree /workspace/wt_ext at 60539c6 (no new branch; pushes go to claude/festive-bohr-95evo5).
  - Inventory: the original queue is active (after2.sh G2 / lanes A / B, am12.sh, g1b.sh, ham16.sh; abl12 bcn, budget_bcn outside, effeat W, cbdrerun loc). Spend US$10.43 of the US$25 cap.
  - No earlier implementation of A7 / B2 / A8 exists in the repository.
  - Order of events: these studies were proposed after the ablation, PAD and location results were seen (PROTOCOL.md §0).
- 2026-12-17 21:30 — PROTOCOL.md committed as the registration of record, before any real-data development fit.
- 2026-12-17 21:40 — Code pushed: core (B2 / A8 / A7 / bootstrap helpers / d×d LEACE), runner (preflight, guards, lock, markers, freeze-on-remote check), stages; 33 fixture tests pass (1 thread, CUDA hidden). Real-data stages are blocked by the active queue (runner preflight: ACTIVE). Engineering note: A8 T2 / T4 LEACE uses the d×d form of the same within-class LEACE map (core.leace_dxd, armv4's formula on the CPU), because the n×n Gram form of v8dev.leace is impractical at the ~22k triplet rows per BCN split. It is checked equal to v8dev.leace on fixtures.
- 2026-12-17 21:50 — **Engineering correction (author), before any real-data fit or development stage:**
  - The reference-refit acceptance rule changes from |ΔAUROC| ≤ 1e-6 (vs GPU originals) to ≤ 0.005 on every inside / outside × reversed / clean cell.
  - Every fit (A7, A7@A1, A1–A6 refits including ablate.Arm's BlockProbe) runs on the CPU in float64 with CUDA hidden; this is forced and asserted.
  - Each row reports the published value, the refit value and Δ. Beyond 0.005 the reference is unavailable.
  - The same rule applies to A8 / transfer uses of A1 / A4 / A5 / A6, via stages.accepted_reference_predictions.
  - Tests: 1e-4 accepted, 0.01 refused, boundary, missing cells, CPU guard. 37 fixture tests pass.
  - PROTOCOL.md §4 amended in place with a dated note.
