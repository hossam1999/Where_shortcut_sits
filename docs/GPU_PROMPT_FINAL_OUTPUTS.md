# Machine prompt — A80 final outputs before the machine is destroyed

```
LAST TASK for this machine (hossam1999/Where_shortcut_sits, branch claude/festive-bohr-95evo5): A80, the outputs the paper still needs. I cannot download an archive, so anything not pushed to the repo is lost when I destroy the machine.
Pull and read docs/extensions/final_outputs_20261223/PROTOCOL.md in full. It wins over anything below.

- I approve committing the per-image predictions of A74 to A79 as described in Part 1: public image IDs, labels, scores and anonymous group numbers only. No patient IDs, no clinical fields. This replaces the earlier rule for these files only.
- I approve committing example photographs under Part 4 only if their ISIC licence is CC-0 or CC-BY. Record the licence of each.
- Skip the private backup archive of A79 step 5; Part 1 replaces it.
- Order: Part 1, Part 4, Part 3, Part 5, then Part 2 (nine-class refit). Push each part as soon as it is done and checked. Use CPU and GPU in parallel where possible.
- Do not select or tune anything. Do not rerun A74 to A79.
- New spend: at most US$2. If the forecast is higher, finish Parts 1, 3, 4 and 5 and ask me about Part 2.
- Push only to this branch, no force-push. Never destroy the machine. No licence acceptance or login for me. Never push weights of PanDerm or other models, features, masks, tokens or other images.
- Code under scripts/replication/extensions/final_outputs/, with tests for the metrics, the column whitelist and the licence check.
- At the end, clone the branch fresh, check every new file against its hash, recompute the primary contrasts from the clone, and then tell me: what was pushed, whether each nine-class model was reproduced, accuracy with intervals, total spend, and whether anything of value would still be lost.
```
