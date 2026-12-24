"""A86: the tables of REPORT.md, built only from the committed results.csv, choices.json and reproduction.json.
    python mw_report.py            prints the tables (between the TABLES markers of REPORT.md, if it exists, they are replaced)
    python mw_report.py check      the tables in REPORT.md equal a fresh build"""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[4]; RES = Path(ROOT / "results/extensions/matched_whole_20261224"); DOC = ROOT / "docs/extensions/matched_whole_20261224/REPORT.md"; T = {"BCN20000": "BCN20000", "PAD": "PAD-UFES-20", "HAM10000": "HAM10000"}; A, Z = "<!-- TABLES -->", "<!-- END TABLES -->"
f3 = lambda x: f"{x:.3f}".replace("-", "−"); sg = lambda x: ("+" if x >= 0.0005 else "") + f3(x); ci = lambda r, a="lo95", b="hi95": f"[{f3(r[a])}, {f3(r[b])}]"; RE = {"above 0": "above 0", "includes 0": "includes 0", "below 0": "**below 0**"}
table = lambda h, rows: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def build(res=RES):
    d = pd.read_csv(res / "results.csv"); v = json.load(open(res / "verdict.json"))["primary"]; g = lambda s, p, k, q: d[(d.set == s) & (d.part == p) & (d.kind == k) & (d.quantity == q) & (d.test_images.isna() | (d.test_images == "all test images"))].iloc[0]; P = lambda s, p, q: next(r for r in v if (r["set"], r["part"], r["quantity"]) == (s, p, q)); o = []; assert len(v) == 12
    au = lambda s, m, t, p=1: f"{f3(g(s, p, 'auroc', f'{m}, {t}').estimate)} {ci(g(s, p, 'auroc', f'{m}, {t}'))}"; two = (("inside", "in"), ("outside", "out"))
    o += ["### Table 1. All twelve registered tests *", table(["Set", "Test", "First", "Second", "Difference", "99.17 % interval", "Interval", "Registered wording"], [[T[r["set"]], r["quantity"], f3(r.get("mask", r.get("first"))), f3(r.get("whole_image", r.get("second"))), sg(r["estimate"]), ci(r, "lo9917", "hi9917"), RE.get(r["result"], r["result"]), r["wording"]] for p in (1, 2) for s in T for r in v if r["set"] == s and r["part"] == p])]
    o += ["### Table 2. Mask against whole image, reversed test (AUROC, 95 % interval) *", table(["Set", "Disc", "Mask", "Whole image", "Mask, unmodified images", "Whole image, unmodified images", "Mask − whole image, unmodified (95 %)"], [[T[s], p, au(s, f"A1-{q}", f"disc {p}"), au(s, f"B1-{q}", f"disc {p}"), au(s, f"A1-{q}", "unmodified"), au(s, f"B1-{q}", "unmodified"), (lambda r: f"{sg(r.estimate)} {ci(r)}")(g(s, 1, "contrast", f"mask - whole image, trained with the disc {p}, unmodified test images"))] for s in T for p, q in two])]
    o += ["### Table 3. Each classifier at both test positions *", table(["Set", "Classifier", "Test: disc inside", "Test: disc outside", "Outside − inside (95 %)"], [[T[s], {"A": "Mask", "B": "Whole image"}[m[0]] + ", trained with the disc " + p, au(s, m, "disc inside"), au(s, m, "disc outside"), (lambda r: f"{sg(r.estimate)} {ci(r)}")(g(s, 1, "loss", f"loss of {m} (disc outside - disc inside)"))] for s in ("BCN20000", "PAD") for p, q in two for m in (f"A1-{q}", f"B1-{q}")])]
    o += [table(["Set", "Interaction (95 %)", "Mask", "Whole image", "Mask − whole image"], [[T[s], "loss when trained inside − loss when trained outside", *[(lambda r: f"{sg(r.estimate)} {ci(r)}")(g(s, 1, "interaction", q)) for q in ("I of the mask (A1)", "I of the whole image (B1)", "I(A1) - I(B1)")]] for s in ("BCN20000", "PAD")])]
    vis = json.load(open((res if (res / "visible.json").exists() else RES) / "visible.json")); o += ["### Table 4. Only marked images whose disc is at least half visible at both positions *", table(["Set", "Marked images kept", "Disc", "Mask", "Whole image", "Mask − whole image (95 %)"], [[T[s], f"{vis[s]['marked images kept']} of {vis[s]['marked']}", r.position, f3(r["mask"]), f3(r.whole_image), f"{sg(r.estimate)} {ci(r)}"] for s in T for _, r in d[(d.set == s) & (d.kind == "visible discs")].iterrows()])]
    M = (("T0", "T0"), ("E0", "Erasure alone"), ("R0", "Reweighting alone"), ("C2", "Balanced single view"), ("T4", "T4")); o += ["### Table 5. One remedy at a time on T0's training (AUROC, 95 % interval) *", table(["Set", "Classifier", "Worse position", "Disc inside", "Disc outside", "Unmodified"], [[T[s], n, *[au(s, m, t, 2) for t in ("worse position", "disc inside", "disc outside", "unmodified")]] for s in T for m, n in M])]
    Q = (("E0 - T0", "Erasure − T0"), ("R0 - T0", "Reweighting − T0"), ("R0 - E0", "Reweighting − erasure"), ("E0 - C2", "Erasure − balanced single view"), ("R0 - C2", "Reweighting − balanced single view"), ("E0 - T4", "Erasure − T4"), ("R0 - T4", "Reweighting − T4")); o += ["### Table 6. Differences at the worse disc position *", table(["Set", *[b for _, b in Q]], [[T[s], *[(lambda r: f"{sg(r.estimate)} {ci(r)}")(g(s, 2, "primary" if q.endswith("T0") else "contrast", f"{q}, worse position")) for q, _ in Q]] for s in T]) + "\n\n95 % intervals; the registered 99.17 % intervals of the first two columns are in Table 1."]
    if (res / "choices.json").exists() and (res / "reproduction.json").exists():
        S = json.load(open(res / "choices.json"))["selection"]; pick = lambda s, p, n: "; ".join((f"{c['alpha']:g}/{c['C']:g}" if p == "1" else f"{c['C']:g}") if (c := S[k]["choices"][n])["status"] == "ok" else c["status"] for k in sorted(S) if k.split("|")[:2] == [p, s]); bad = lambda s: sum(len(c["failed"]) for k, r in S.items() if k.split("|")[1] == s for c in r["choices"].values())
        o += ["### Table 7. Chosen settings (by split)", table(["Set", "Whole image, inside (α/C)", "Whole image, outside (α/C)", "Erasure (C)", "Reweighting (C)", "Failed settings"], [[T[s], pick(s, "1", "B1-in"), pick(s, "1", "B1-out"), pick(s, "2", "E0"), pick(s, "2", "R0"), bad(s)] for s in T])]
        R = json.load(open(res / "reproduction.json"))["rows"]; o += ["### Table 8. Older classifiers: recorded and rebuilt AUROC", table(["Set", "Classifier", "Test images", "Recorded", "Rebuilt", "Difference"], [[T[r["set"]], r["model"], r["test_condition"], f"{r['recorded']:.4f}", f"{r['rebuilt']:.4f}", f"{r['difference']:+.4f}".replace("-", "−")] for r in R])]
    return "\n\n".join(o)


if __name__ == "__main__":
    t = build(Path(sys.argv[2]) if sys.argv[1:2] == ["dry"] else RES); x = DOC.read_text() if DOC.exists() else None
    if sys.argv[1:2] == ["check"]: assert x.split(A)[1].split(Z)[0].strip() == t; print("IDENTICAL tables")
    elif x and sys.argv[1:2] != ["dry"]: a, r = x.split(A); DOC.write_text(a + A + "\n\n" + t + "\n\n" + Z + r.split(Z)[1]); print("TABLES written")
    else: print(t)
