"""A73 closeout task 3: one evidence matrix across T2, T4, C2, X2-A / B / C / D, X3 (+ controls) from the saved result tables (no fit, no new
bootstrap).  Worst-position point values are the minimum over inside / outside of the per-position values; the 95 % interval shown is that
of the worse position (per-position intervals; paired family intervals stay in each study's family file).

    python method_matrix.py -> results/extensions/closeout/method_matrix.csv
"""
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[4]; RX = ROOT / "results/extensions"
SRC = [("X3", RX / "x3/x3_results.csv", None), ("X2-C/D", RX / "x2_final/x2cd_results_cd.csv", ("X2-C", "X2-D")), ("X2", RX / "x2/x2_results.csv", ("X2",)), ("X2opt", RX / "x2/x2_optional.csv", ("X2",))]
NAME = {"presence": "X2-A", "X2": "X2-B"}
INFO = {"C2": ("labels only", "1 view per original (C2 rows)", "none", "whole image"),
        "X2-A": ("+ disc presence", "C2 rows; LEACE on C2 rows", "disc presence (training)", "whole image"),
        "X2-B": ("+ disc presence and location", "C2 rows; LEACE on C2 rows", "disc presence + location (training)", "whole image"),
        "X2-C": ("+ disc presence + natural flags", "C2 rows; LEACE on C2 rows", "disc + natural-artifact flags (training)", "whole image"),
        "X2-D": ("+ disc presence + natural flags", "C2 rows; LEACE on all three views", "disc + natural-artifact flags (training)", "whole image"),
        "T2": ("+ disc presence + natural flags", "triplets (3 views per original); LEACE on triplets", "disc + natural-artifact flags (training)", "whole image"),
        "T4": ("+ disc presence + natural flags, pair penalty", "triplets; LEACE on triplets", "disc + natural-artifact flags (training)", "whole image"),
        "T4-prior": ("as T4; decision threshold p > training prevalence", "as T4", "as T4", "whole image"),
        "balanced": ("as T4; equal class mass, mean of 3 view losses", "triplets; T4 transform", "as T4", "whole image"),
        "X3": ("as T4; equal class mass, within-original tilted loss", "triplets; T4 transform", "as T4", "whole image")}
EPS = [("pad_disc", "clean", "PAD clean"), ("pad_disc", "reversed", "PAD reversed disc"), ("bcn_disc", "clean", "BCN clean"), ("bcn_disc", "reversed", "BCN reversed disc"),
       ("bcn_hair", "hair", "BCN transferred hair"), ("cbd_disc", "clean", "CBDebug clean"), ("cbd_disc", "reversed", "CBDebug reversed disc")]


def main():
    rows = {}
    for study, f, only in SRC:
        if not f.exists(): continue
        a = pd.read_csv(f); a = a[a.kind == "arm"]
        for ep, t, lab in EPS:
            q = a[(a.endpoint == ep) & (a.test == t)]
            if t == "clean": q = q[q.position == "inside"]
            for arm, g in q.groupby("arm"):
                nm = NAME.get(arm, arm)
                if nm not in INFO or (only and arm not in only) or (nm, lab) in rows: continue
                for m in ("auroc", "bacc", "sensitivity", "specificity"):
                    w = g.loc[g[m].idxmin()]
                    rows.setdefault((nm, lab), {})[m] = w[m]; rows[(nm, lab)][f"{m}_lo95"] = w[f"{m}_lo95"]; rows[(nm, lab)][f"{m}_hi95"] = w[f"{m}_hi95"]
                rows[(nm, lab)]["source"] = f.name
    out = []
    for (nm, lab), v in rows.items():
        s, tr, ann, inf = INFO[nm]; out.append({"method": nm, "endpoint": lab, "supervision": s, "training_rows": tr, "annotation_required": ann, "inference": inf, **v})
    d = pd.DataFrame(out); order = list(INFO); d["o"] = d.method.map(order.index); d["e"] = d.endpoint.map([e[2] for e in EPS].index)
    d = d.sort_values(["o", "e"]).drop(columns=["o", "e"]); (RX / "closeout").mkdir(parents=True, exist_ok=True); d.to_csv(RX / "closeout/method_matrix.csv", index=False)
    print(d.pivot_table(index="method", columns="endpoint", values="auroc", sort=False).round(3).to_string()); print(d.pivot_table(index="method", columns="endpoint", values="bacc", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
