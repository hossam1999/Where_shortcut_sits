import pandas as pd, sys
T = pd.read_csv("<WORKSPACE>/data/extensions/t4zb_v1/t4z_tables.csv"); f = lambda r: f"{r.value:.4f} [{r.lo95:.4f}, {r.hi95:.4f}]"
L = ["# T4-Z (binary) next to T4 — manuscript Tables 1–4", "", "Registration T4ZB-20261220-v1 (exploratory, reused test sets, descriptive; T4's frozen per-split C / λ; T4, probe and CBDebug read from saved predictions, not rerun). T4-Z needs a lesion box at inference; T4 does not.", ""]
L += ["## Table 1 — reversed-test AUROC (BCN, PAD)", "", "| dataset | position | probe (A0) | T4 | T4-Z | T4-Z − probe | T4-Z − T4 |", "|---|---|---|---|---|---|---|"]
for ds in ("bcn", "pad"):
    for v in ("inside", "outside"):
        g = lambda arm, kind="AUROC": T[(T.dataset == ds) & (T.kind == kind) & (T.arm == arm) & (T.position == v) & (T.test == "reversed")]
        c = [f(g(a).iloc[0]) if len(g(a)) else "—" for a in ("A0", "T4", "T4-Z")] + [f(g(a, "paired difference AUROC").iloc[0]) if len(g(a, "paired difference AUROC")) else "—" for a in ("T4-Z - A0", "T4-Z - T4")]
        L.append(f"| {ds.upper()} | {v} | " + " | ".join(c) + " |")
L += ["", "## Table 2 — ISIC / CBDebug intersection (same rows and draws as closeout/baseline_audit)", "", "| row | clean | worse-position reversed |", "|---|---|---|"]
for k, arms in (("intersection-only AUROC", ("CBDebug", "T4", "T4-Z")), ("intersection-only paired difference vs reproduced CBDebug", ("T4", "T4-Z"))):
    for a in arms:
        q = T[(T.dataset == "cbd") & (T.table == "2") & (T.kind == k) & (T.arm == a)].set_index("test")
        L.append(f"| {a}{' − CBDebug' if 'paired' in k else ''} | " + " | ".join(f(q.loc[t]) for t in ("clean", "reversed")) + " |")
L += ["", "## Table 3 — worse-position AUROC", "", "| endpoint | T4 | T4-Z | T4-Z − T4 |", "|---|---|---|---|"]
for ds, kind, lab in (("bcn", "", "BCN disc"), ("pad", "", "PAD disc"), ("cbd", "", "ISIC (CBDebug splits) disc, full T4 test rows"), ("bcn", " (hair)", "BCN transferred hair"), ("bcn", " (neut)", "BCN neutral paste")):
    a = T[(T.dataset == ds) & (T.kind == ("worse-position AUROC (reversed)" if not kind else f"worse-position AUROC{kind}"))]
    d = T[(T.dataset == ds) & (T.kind == ("worse-position paired difference" if not kind else f"worse-position paired difference{kind}")) & (T.arm == "T4-Z - T4")]
    L.append(f"| {lab} | {f(a[a.arm == 'T4'].iloc[0])} | {f(a[a.arm == 'T4-Z'].iloc[0])} | {f(d.iloc[0])} |")
L += ["", "## Table 4 — reversed test, minimum over positions", "", "| dataset | threshold | arm | BACC | sensitivity | specificity |", "|---|---|---|---|---|---|"]
for _, r in T[T.table == "4"].iterrows(): L.append(f"| {r.dataset.upper()} | {r.kind[10:]} | {r.arm} | {r.bacc:.4f} | {r.sensitivity:.4f} | {r.specificity:.4f} |")
L += ["", "Intervals: 95 % percentile, 10,000 A8 FoldBoot draws (Table 2: the closeout intersection draws). Figure 3 (other encoders) is not extended: no ring features."]
open(sys.argv[1], "w").write("\n".join(L) + "\n"); print("\n".join(L))
