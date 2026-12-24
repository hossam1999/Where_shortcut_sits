"""A88: the tables of REPORT.md, built only from committed files (results.csv, per_split.csv, verdict.json, choices.json).
    python lx_report.py            writes the tables between the TABLES markers of REPORT.md (prints them if there is no report yet)
    python lx_report.py check      the tables in REPORT.md equal a fresh build
    python lx_report.py dry DIR    prints them from another results folder"""
import json, sys
from collections import Counter
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]; RES = ROOT / "results/extensions/last_checks_20261224"; DOC = ROOT / "docs/extensions/last_checks_20261224/REPORT.md"; A, Z = "<!-- TABLES -->", "<!-- END TABLES -->"
LINKS = ("50/50", "60/40", "70/30", "80/20", "90/10"); POS = ("inside", "outside"); CLF = {"A1-in": "Mask, trained with the disc inside", "A1-out": "Mask, trained with the disc outside", "B1-in": "Whole image, trained with the disc inside", "B1-out": "Whole image, trained with the disc outside"}; TITLE = {"HIBA": "HIBA", "BCN20000": "BCN20000", "PAD": "PAD-UFES-20", "HAM10000": "HAM10000"}; NL = "no link to the label"
f3 = lambda x: f"{x:.3f}".replace("-0.000", "0.000").replace("-", "−"); sg = lambda x: ("+" if x >= 0.0005 else "") + f3(x); ci = lambda r, a="lo95", b="hi95": f"[{f3(r[a])}, {f3(r[b])}]"; val = lambda r: f"{f3(r['estimate'])} {ci(r)}"; dif = lambda r: f"{sg(r['estimate'])} {ci(r)}"; table = lambda h, R: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, r)) + " |" for r in R])


def build(res=RES):
    d = pd.read_csv(res / "results.csv"); s = pd.read_csv(res / "per_split.csv"); o = []
    def g(q, **k):
        x = d[d.quantity == q]
        for c, v in k.items(): x = x[x[c] == v]
        assert len(x) <= 1, (q, k); return x.iloc[0] if len(x) else None
    show = lambda r, f=val: "–" if r is None else r["result"] if pd.isna(r.get("estimate")) else f(r); W = lambda l, v: g(f"W: mask - whole image, link {l}, disc {v}")
    o += ["### Table 1. Family W: mask − whole image at weaker links, HIBA, mean of five assignments *", table(["Link", "Disc (training and test)", "Mask", "Whole image", "Difference", "98.75 % interval", "Result"], [[l, v, f3(r["mask"]), f3(r["whole_image"]), sg(r["estimate"]), ci(r, "lo9875", "hi9875"), r["result"]] for v in POS for l in ("60/40", "70/30") for r in [W(l, v)]])]
    o += ["### Table 2. All links, HIBA, reversed test (AUROC, 95 % interval) *", table(["Disc", "Link", "Mask", "Whole image", "Mask − whole image"], [[v, l, val(g(f"mask, link {l}, disc {v}")), val(g(f"whole image, link {l}, disc {v}")), dif(W(l, v))] for v in POS for l in LINKS])]
    sp = lambda r: f"{sg(r['smallest_assignment'])} to {sg(r['largest_assignment'])}; {r['sd_over_assignments']:.3f}"; G = {l: g(f"gain of the mask outside minus inside, link {l}") for l in LINKS}; o += ["### Table 3. Gain of the mask outside minus inside, and spread over the five assignments *", table(["Link", "Gain outside − gain inside (95 %)", "Its range; SD", "Gain inside: range; SD", "Gain outside: range; SD"], [[l, dif(G[l]), sp(G[l]), sp(W(l, "inside")), sp(W(l, "outside"))] for l in LINKS])]
    p = s[s.part == 1]; o += ["### Table 4. Mask − whole image for every assignment *", table(["Disc", "Link", *[f"Assignment {k}" for k in range(5)]], [[v, l, *[sg(p[(p.position == v) & (p.link == l) & (p.assignment == k)].estimate.iloc[0]) for k in range(5)]] for v in POS for l in LINKS])]
    if (res / "choices.json").exists():
        S = json.load(open(res / "choices.json"))["selection"]["1"]; o += ["### Table 5. Settings chosen for the whole-image classifiers (alpha/C: number of the 25 fits)", table(["Link", "Trained with the disc inside", "Trained with the disc outside", "Failed settings"], [[l, *[", ".join(f"{k}: {n}" for k, n in sorted(Counter(f"{c['alpha']:g}/{c['C']:g}" if c["status"] == "ok" else "failed" for t in S.values() if t["link"] == int(l[:2]) for q, c in t["choices"].items() if q.endswith(a)).items())) for a in ("B1-in", "B1-out")], sum(c["n_failed_candidates"] for t in S.values() if t["link"] == int(l[:2]) for c in t["choices"].values())] for l in LINKS])]
    o += ["### Table 6. A disc without a link at test: every photograph carries it with probability 50 % (AUROC, 95 % interval) *", table(["Data set", "Classifier", "Unmodified", "Disc inside, no link", "Disc outside, no link", "Cost inside", "Cost outside"], [[TITLE[t], CLF[a], show(g(f"{a}, unmodified", set=t)), *[show(g(f"{a}, disc {v}, {NL}", set=t)) for v in POS], *[show(g(f"{a}: disc {v}, {NL} - unmodified", set=t), dif) for v in POS]] for t in TITLE for a in CLF]) + "\n\nCost: no link minus unmodified."]
    o += ["### Table 7. The same classifiers with the reversed link at test, for comparison (committed in A74, A83, A86) *", table(["Data set", "Classifier", "Disc inside, reversed link", "Disc outside, reversed link"], [[TITLE[t], CLF[a], *[show(g(f"{a}, disc {v}", set=t)) for v in POS]] for t in TITLE for a in CLF]) + "\n\n–: not scored in the earlier study."]
    o += ["### Table 8. Mask − whole image when the disc has no link at test (95 % interval) *", table(["Data set", "Trained with the disc", "Disc inside at test", "Disc outside at test"], [[TITLE[t], w, *[dif(g(f"mask - whole image, trained with the disc {w}, disc {v}, {NL}", set=t)) for v in POS]] for t in TITLE for w in POS])]
    Cs = ("0.01", "0.03", "0.1", "0.3", "1", "3", "10", "30"); o += ["### Table 9. Erasure alone and reweighting alone at every C, reversed test, mean of five splits (AUROC, 95 % interval) *", table(["Benchmark", "C", "Erasure alone (N1)", "Reweighting alone (RW-all)", "RW-all − N1", "Fitted in"], [[b, c, *[show(g(f"{a}, C = {c}", benchmark=b)) for a in ("N1", "RW-all")], show(g(f"RW-all - N1, C = {c}", benchmark=b), dif), g(f"N1, C = {c}", benchmark=b)["source"]] for b in ("ISIC 2018", "ISIC 2019") for c in Cs])]
    r = g("RW-all - N1, unbiased test"); o += ["### Table 10. Unbiased ISIC 2019 test: classifiers of A87 (bias 1, split 1) *", table(["Classifier", "AUROC (95 %)"], [[n, val(g(f"{a}, unbiased test"))] for a, n in (("N0", "Plain (N0)"), ("N1", "Erasure alone (N1)"), ("RW-all", "Reweighting alone (RW-all)"))] + [["RW-all − N1", f"{dif(r)}: {r['result']}"]]) + f"\n\n{int(r['images'])} images."]
    return "\n\n".join(o)


if __name__ == "__main__":
    t = build(Path(sys.argv[2]) if sys.argv[1:2] == ["dry"] else RES); x = DOC.read_text() if DOC.exists() else None
    if sys.argv[1:2] == ["check"]: assert x.split(A)[1].split(Z)[0].strip() == t; print("IDENTICAL tables")
    elif x and sys.argv[1:2] != ["dry"]: a, r = x.split(A); DOC.write_text(a + A + "\n\n" + t + "\n\n" + Z + r.split(Z)[1]); print("TABLES written")
    else: print(t)
