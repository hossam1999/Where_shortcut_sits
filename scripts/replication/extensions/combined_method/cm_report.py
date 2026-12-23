"""A84: one table, T5 / T4 / reweighting / best other method on every set and test, with the winner of each row.  Written before any test score.   python cm_report.py"""
import sys
from pathlib import Path
import pandas as pd
RES = Path(__file__).resolve().parents[4] / "results/extensions/combined_method_20261223"; ROLE = {"T5": "T5", "T5-9": "T5", "T4": "T4", "T4-9-Z": "T4", "RW-all": "reweighting"}; VARIANT = ("T4-bal",)


def winners(d):
    """d: rows of results.csv.  Highest value wins; the location loss is left out (its best value is 0).  T4-bal is T4 with other settings, so it is listed but does not count as another method."""
    v = d[(d.kind == "value") & ~d.quantity.str.contains("location loss")].copy(); v[["model", "test_set"]] = v.quantity.str.split(", ", n=1, expand=True); O = []
    for (p, s, t, m), g in v.groupby(["part", "set", "test_set", "measure"], sort=False):
        x = dict(zip(g.model, g.estimate)); r = {"label": "*", "part": p, "set": s, "test": t, "measure": m}
        for a, q in ROLE.items():
            if a in x: r[q] = x[a]
        o = {a: y for a, y in x.items() if a not in ROLE and a not in VARIANT}
        if o: b = max(o, key=o.get); r["best_other"], r["best_other_method"] = o[b], b
        c = {("T5" if a.startswith("T5") else a): y for a, y in x.items() if a not in VARIANT}; b = max(c, key=c.get); r["winner"] = b; n = max(y for a, y in c.items() if a != "T5"); r["T5_minus_best_comparator"] = c["T5"] - n; k = max((a for a in c if a != "T5"), key=lambda a: c[a])
        z = d[(d.part == p) & (d.set == s) & (d.measure == m) & d.kind.isin(["contrast", "primary", "no loss"]) & (d.quantity == f"{'T5-9' if 'T5-9' in x else 'T5'} - {k}, {t}")]
        if len(z): r["lo95"], r["hi95"] = z.lo95.iloc[0], z.hi95.iloc[0]
        O.append(r)
    return pd.DataFrame(O)


if __name__ == "__main__":
    d = pd.read_csv(RES / "results.csv", dtype={"part": str}); w = winners(d); w.to_csv(RES / "winners.csv", index=False); print(w.drop(columns="label").round(3).to_string())
