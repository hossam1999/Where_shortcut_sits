"""A87: the tables of REPORT.md, built only from committed files (results.csv, per_split.csv, verdict.json, choices.json, reproduction_*.json).
    python rt_report.py            writes the tables between the TABLES markers of REPORT.md (prints them if there is no report yet)
    python rt_report.py check      the tables in REPORT.md equal a fresh build
    python rt_report.py dry DIR    prints them from another results folder"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]; RES = ROOT / "results/extensions/retune_isic_20261224"; DOC = ROOT / "docs/extensions/retune_isic_20261224/REPORT.md"; A, Z = "<!-- TABLES -->", "<!-- END TABLES -->"
ARMS = {"ISIC 2018": ("N0", "N1", "RW-all", "T4", "T5"), "ISIC 2019": ("N0", "N1", "RW-all")}; KEY = {"ISIC 2018": "2018", "ISIC 2019": "2019"}; CS = ("0.3", "1", "3", "10", "30"); NAME = {"N0": "Plain (N0)", "N1": "Erasure alone (N1)", "RW-all": "Reweighting alone (RW-all)", "T4": "T4", "T5": "T5"}
f3 = lambda x: f"{x:.3f}".replace("-", "−"); sg = lambda x: ("+" if x >= 0.0005 else "") + f3(x); ci = lambda r, a="lo95", b="hi95": f"[{f3(r[a])}, {f3(r[b])}]"; table = lambda h, R: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, r)) + " |" for r in R])


def build(res=RES):
    d = pd.read_csv(res / "results.csv"); s = pd.read_csv(res / "per_split.csv"); v = json.load(open(res / "verdict.json")); g = lambda b, k, q: d[(d.benchmark == b) & (d.kind == k) & (d.quantity == q)].iloc[0]; val = lambda b, k, q: f"{f3(g(b, k, q).estimate)} {ci(g(b, k, q))}"; o = []; rep = [r for y in ("2018", "2019") for r in json.load(open(RES / f"reproduction_{y}.json"))["rows"]]
    o += ["### Table 1. Old and new values, reversed test, mean of five splits (AUROC, 95 % interval) *", table(["Benchmark", "Classifier", "Old settings", "New settings", "New − old"], [[b, NAME[a], val(b, "auroc", f"{a} | old"), val(b, "auroc", f"{a} | new"), sg(g(b, "auroc", f"{a} | new").estimate - g(b, "auroc", f"{a} | old").estimate)] for b, q in ARMS.items() for a in q]) + "\n\n" + f"For comparison, ISIC 2018, old values: T4 with A84's balanced validation score {val('ISIC 2018', 'auroc', 'T4-bal | old')}; our CPT run {val('ISIC 2018', 'auroc', 'CPT | old')}."]
    old = lambda b, x, y: g(b, "auroc", f"{x} | old").estimate - g(b, "auroc", f"{y} | old").estimate; o += ["### Table 2. Registered tests *", table(["Test", "Benchmark", "Difference", "98.33 % interval", "Interval", "Difference with the old settings"], [[r["quantity"].replace(" - ", " − "), r["benchmark"], sg(r["estimate"]), ci(r, "lo9833", "hi9833"), r["result"], sg(old(r["benchmark"], *r["quantity"].split(": ")[1].split(" - ")))] for r in sorted(v["primary"], key=lambda r: r["quantity"])])]
    o += ["### Table 3. T4 and T5 against our CPT run, ISIC 2018 (95 % interval) *", table(["Difference", "New settings", "Old settings"], [[f"{a} − CPT", (lambda r: f"{sg(r.estimate)} {ci(r)}")(g("ISIC 2018", "contrast", f"{a} - CPT")), sg(old("ISIC 2018", a, "CPT"))] for a in ("T4", "T5")])]
    E = d[d.kind == "every C"].set_index(["benchmark", "quantity"]); o += ["### Table 4. Test AUROC at every C, mean of five splits (95 % interval) *", table(["Benchmark", "Classifier", *[f"C = {c}" for c in CS], "Highest − lowest"], [[b, NAME[a], *[f"{f3(E.loc[(b, f'{a} | C={c}')].estimate)} {ci(E.loc[(b, f'{a} | C={c}')])}" if (b, f"{a} | C={c}") in E.index else "failed in a split" for c in CS], (lambda x: f3(max(x) - min(x)))([E.loc[(b, f"{a} | C={c}")].estimate for c in CS if (b, f"{a} | C={c}") in E.index])] for b in ARMS for a in ("N1", "RW-all")])]
    o += [table(["Benchmark", "RW-all − N1 at the same C", *[f"C = {c}" for c in CS]], [[b, "difference", *[sg(E.loc[(b, f"RW-all | C={c}")].estimate - E.loc[(b, f"N1 | C={c}")].estimate) if all((b, f"{a} | C={c}") in E.index for a in ("N1", "RW-all")) else "–" for c in CS]] for b in ARMS])]
    p = lambda b, q, k: s[(s.benchmark == b) & (s.quantity == q) & (s.split == k)].iloc[0]; o += ["### Table 5. Per split (AUROC) *", table(["Benchmark", "Classifier", *[f"Split {k}" for k in range(1, 6)]], [[b, f"{a}, {t}", *[f3(p(b, f"{a} | {t}", k).estimate) for k in range(1, 6)]] for b, q in ARMS.items() for a in q for t in ("old", "new")] + [[b, "RW-all − N1, new (95 %)", *[(lambda r: f"{sg(r.estimate)} {ci(r)}")(p(b, "RW-all - N1", k)) for k in range(1, 6)]] for b in ARMS])]
    if (res / "choices.json").exists():
        S = json.load(open(res / "choices.json"))["selection"]; show = lambda c: ("failed" if c["status"] != "ok" else (f"{c['lambda']:g}/" if c["lambda"] else "") + f"{c['C']:g}"); q = lambda b, a: [S[f"{KEY[b]}|{k}|{a}"] for k in range(1, 6)]; left = lambda z: max(w[c]["largest_difference"] for f in z["folds"] for w in [f["held_out_weights"]] for c in w if c.startswith("label"))
        o += ["### Table 6. Chosen settings (C, for T4 and T5 lambda/C) and cross-validation scores", table(["Benchmark", "Classifier", *[f"Split {k}" for k in range(1, 6)], "Mean score", "Failed settings"], [[b, a, *[show(z["choice"]) for z in q(b, a)], f3(np.mean([z["choice"].get("score", np.nan) for z in q(b, a)])), sum(len(z["failed_in_cross_validation"]) + sum(bool(r["failure"]) for r in z["refits"].values()) for z in q(b, a))] for b in ARMS for a in ARMS[b]])]
        o += ["### Table 7. What the held-out weights left over", table(["Benchmark", "Largest remaining difference of an artifact share, worst fold, by split", "Folds (of 25) with a difference above 0.05"], [[b, "; ".join(f"{left(z):.2f}" for z in q(b, "N1")), sum(max(f["held_out_weights"][c]["largest_difference"] for c in f["held_out_weights"] if c.startswith("label")) > .05 for z in q(b, "N1") for f in z["folds"])] for b in ARMS])]
    o += ["### Table 8. Reproduction of split 1 at the recorded settings", table(["Benchmark", "Classifier", "Committed", "Fitted again", "Difference"], [[r["benchmark"], r["classifier"], f"{r['committed']:.6f}", f"{r['refitted']:.6f}", f"{r['difference']:.1e}"] for r in rep])]
    return "\n\n".join(o)


if __name__ == "__main__":
    t = build(Path(sys.argv[2]) if sys.argv[1:2] == ["dry"] else RES); x = DOC.read_text() if DOC.exists() else None
    if sys.argv[1:2] == ["check"]: assert x.split(A)[1].split(Z)[0].strip() == t; print("IDENTICAL tables")
    elif x and sys.argv[1:2] != ["dry"]: a, r = x.split(A); DOC.write_text(a + A + "\n\n" + t + "\n\n" + Z + r.split(Z)[1]); print("TABLES written")
    else: print(t)
