# A7 / PAD-B2 / A8 extension STATUS (append-only, UTC)

- 2026-12-17 21:30 — Started under A73 am. 17. Isolated detached worktree /workspace/wt_ext at 60539c6 (no new branch; pushes go to claude/festive-bohr-95evo5).
  - Inventory: the original queue is active (after2.sh G2 / lanes A / B, am12.sh, g1b.sh, ham16.sh; abl12 bcn, budget_bcn outside, effeat W, cbdrerun loc). Spend US$10.43 of the US$25 cap.
  - No earlier implementation of A7 / B2 / A8 exists in the repository.
  - Order of events: these studies were proposed after the ablation, PAD and location results were seen (PROTOCOL.md §0).
- 2026-12-17 21:30 — PROTOCOL.md committed as the registration of record, before any real-data development fit.
- 2026-12-17 21:40 — Code pushed: core (B2 / A8 / A7 / bootstrap helpers / d×d LEACE), runner (preflight, guards, lock, markers, freeze-on-remote check), stages; 33 fixture tests pass (1 thread, CUDA hidden). Real-data stages are blocked by the active queue (runner preflight: ACTIVE). Engineering note: A8 T2 / T4 LEACE uses the d×d form of the same within-class LEACE map (core.leace_dxd, armv4's formula on the CPU), because the n×n Gram form of v8dev.leace is impractical at the ~22k triplet rows per BCN split. It is checked equal to v8dev.leace on fixtures.
