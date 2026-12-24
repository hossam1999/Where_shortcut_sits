"""A84: markdown tables of REPORT.md and the winner of every threshold measure.  Written after scoring; reads only the committed aggregates, computes no new test.
    python cm_tables.py      writes results/.../measures_winners.csv and docs/.../TABLES.md"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]; RES = ROOT / "results/extensions/combined_method_20261223"; DOC = ROOT / "docs/extensions/combined_method_20261223"
NAME = {"ISIC2018": "ISIC 2018 traps", "ISIC2019": "ISIC 2019 traps, bias 1", "ISIC2019b09": "ISIC 2019 traps, bias 0.9", "HIBA": "HIBA", "hair": "ISIC 2019 natural hair", "BCN20000": "BCN20000", "PAD": "PAD-UFES-20", "HAM10000": "HAM10000"}
f3 = lambda x: "–" if pd.isna(x) else f"{x:.3f}"; s3 = lambda x: "–" if pd.isna(x) else f"{x:+.3f}".replace("-", "−")
ci = lambda a, b: "–" if pd.isna(a) else f"[{s3(a)}, {s3(b)}]"


def md(d): return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns), *("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))])


def measure_winners():
    """Highest value of each measure among the classifiers with committed validation scores.  A comparator with several training conditions or seeds counts once per condition; T4-bal is a T4 variant and is left out.  In the hair set only classifiers trained with hair at the same place are compared."""
    m = pd.read_csv(RES / "measures.csv"); m = m[m.model != "T4-bal"]; O = []
    for (s, t, th, q), g in m.groupby(["set", "test_condition", "threshold", "measure"], sort=False):
        for tr, z in (g.groupby("train_condition", sort=False) if s == "hair" else [("", g)]):
            five = z[z.model == "T5"]; assert len(five) <= 1
            if not len(five): continue
            r = {"label": "*", "set": NAME[s], "trained_with": tr, "test": t, "threshold": th, "measure": q, "T5": five.estimate.iloc[0]}
            for a, c in (("T4", "T4"), ("RW-all", "reweighting")):
                x = z[z.model == a]; assert len(x) <= 1, (s, t, th, q, a); r[c] = x.estimate.iloc[0] if len(x) else None
            o = z[~z.model.isin(["T5", "T4", "RW-all"])]
            if len(o): b = o.loc[o.estimate.idxmax()]; r["best_other"], r["best_other_method"] = b.estimate, b.model + ("" if s == "hair" or b.train_condition in ("one fit", "unmodified", "bias 1") else f" ({b.train_condition})")
            c = z.loc[z.estimate.idxmax()]; r["winner"] = c.model; O.append(r)
    return pd.DataFrame(O)


if __name__ == "__main__":
    d = pd.read_csv(RES / "results.csv", dtype={"part": str}); w = pd.read_csv(RES / "winners.csv", dtype={"part": str}); m = measure_winners(); m.to_csv(RES / "measures_winners.csv", index=False); T = ["# A84 — full tables", "", "Every row is \"*\". Made by `cm_tables.py` from the committed aggregates. T4-bal (T4 with other settings) does not count as a method. \"Winner\" is the highest estimate; most differences are small, so read the interval too."]
    T += ["", "## 1. AUROC and nine-class measures: every set and test", "", md(pd.DataFrame({"Set": w.set, "Test": w.test, "Measure": w.measure, "T5": w.T5.map(f3), "T4": w.T4.map(f3), "Reweighting": w.reweighting.map(f3), "Best other": [f3(a) + ("" if pd.isna(b) else f" ({b})") for a, b in zip(w.best_other, w.best_other_method)], "Winner": w.winner, "T5 − best comparator [95 %]": [s3(a) + " " + ci(b, c) for a, b, c in zip(w.T5_minus_best_comparator, w.lo95, w.hi95)]}))]
    c = d[d.kind.isin(["primary", "no loss", "contrast"])]; T += ["", "## 2. Every contrast of T5", "", md(pd.DataFrame({"Set": c.set, "Contrast": c.quantity, "Measure": c.measure, "Estimate": c.estimate.map(s3), "95 % interval": [ci(a, b) for a, b in zip(c.lo95, c.hi95)], "Kind": c.kind}))]
    r = d[d.kind == "refit check"]; T += ["", "## 3. Refits of T3 and T4 against their recorded AUROC", "", md(pd.DataFrame({"Set": r.set, "Classifier and test": r.quantity.str.replace(": refit - recorded", ""), "Recorded": r.recorded.map(lambda x: f"{x:.4f}"), "Refit": r.refit.map(lambda x: f"{x:.4f}"), "Difference": r.estimate.map(lambda x: f"{x:+.4f}".replace("-", "−")), "Result": r.result}))]
    k = m[m.measure.isin(["accuracy", "balanced_accuracy", "sensitivity", "specificity"])]; T += ["", "## 4. Accuracy, balanced accuracy, sensitivity and specificity", "", "At threshold 0.5 and at each classifier's own validation threshold. Only classifiers with committed validation scores are included. Intervals of every classifier are in `measures.csv`.", "", md(pd.DataFrame({"Set": k.set, "Trained with": k.trained_with.fillna("").replace("", "–"), "Test": k.test, "Threshold": k.threshold, "Measure": k.measure.str.replace("_", " "), "T5": k.T5.map(f3), "T4": k.T4.map(f3), "Reweighting": k.reweighting.map(f3), "Best other": [f3(a) + ("" if pd.isna(b) else f" ({b})") for a, b in zip(k.best_other, k.best_other_method)], "Winner": k.winner}))]
    (DOC / "TABLES.md").write_text("\n".join(T) + "\n"); print("TABLES", len(w), len(m)); print(w.winner.value_counts().to_dict()); print(m.groupby(["set", "threshold", "winner"]).size().to_string())
