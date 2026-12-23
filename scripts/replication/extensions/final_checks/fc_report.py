"""A83, last step: tables from stats_part1-4.json, and the check of a fresh clone.  Nothing is fitted or scored here.
    python fc_report.py tables          results.csv, per_fold.csv, tables.md
    python fc_report.py manifest        manifest.json: sha256 of every committed A83 file
    python fc_report.py clone <dir>     in a fresh clone: every hash, then statistics and tables rebuilt while anything under /workspace/data is blocked"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fc as L; import el_report as ER; ci, grid, sha, GUARD = ER.ci, ER.grid, ER.sha, ER.GUARD
PLACES = ("scripts/replication/extensions/final_checks", "tests/extensions/final_checks", "results/extensions/final_checks_20261223", "results/predictions/A83_final_checks", "docs/extensions/final_checks_20261223"); MAN = L.RES / "manifest.json"; PARTS = ("1", "2", "3", "4")


def stats(): return {p: json.load(open(L.RES / f"stats_part{p}.json")) for p in PARTS}


def rows(S, p, **kw): return [r for r in S[p]["rows"] if all(r.get(k) == v for k, v in kw.items())]


def one(S, p, **kw): r = rows(S, p, **kw); assert len(r) == 1, (p, kw, len(r)); return r[0]


def tables(S):
    B = json.load(open(L.RES / "balance_rule.json")); o = ["### The six primary tests", ""] + grid(["Label", "Test", "Estimate [99.17 % interval]", "Valid draws", "Result"], [["*", r["quantity"] + (f" ({r['benchmark']})" if r.get("benchmark") else ""), ci(r, "lo9917", "hi9917", "+"), f"{r['n_valid']:,}", r["result"]] for p in PARTS for r in rows(S, p, kind="primary")]); T = ("all test images", "discs at least half visible in both positions"); n = {t: rows(S, "1", kind="interaction", test_images=t)[0]["images"] for t in T}
    o += ["### Part 1: the mask against the whole image, HIBA [95 % interval]", ""]; Q = []
    for r in rows(S, "1", test_images=T[0]):
        if r["kind"] in ("primary", "loss", "interaction", "auroc"): v = [x for x in rows(S, "1", test_images=T[1]) if x["quantity"] == r["quantity"]]; Q.append(["*", r["quantity"], ci(r), ci(v[0])])
    o += grid(["Label", "Quantity"] + [f"{t} ({n[t]:,} images)" for t in T], Q); K = ("balanced accuracy at 0.5", "sensitivity at 0.5", "specificity at 0.5"); q = [r["quantity"] for r in rows(S, "1", kind=K[0], test_images=T[0])]
    o += ["### Part 1: at threshold 0.5, all test images [95 % interval]", ""] + grid(["Label", "Classifier and test images", *K], [["*", x, *(ci(one(S, "1", kind=k, quantity=x, test_images=T[0])) for k in K)] for x in q])
    g = lambda q, l: [r for r in S["2"]["rows"] if r["quantity"].replace("C3: ", "").startswith(f"{q}, link {l}/")][0]
    o += ["### Part 2: link strength, HIBA, masked classifier, mean of five assignments [95 % interval]", ""] + grid(["Label", "Link in training (disc in melanoma / other)", "I", "Smallest and largest of the five assignments", "SD over assignments", "Loss, trained inside", "Loss, trained outside"], [["*", f"{l}/{100 - l}", ci(g("I", l)), f"{g('I', l)['smallest_seed']:.3f} to {g('I', l)['largest_seed']:.3f}", f"{g('I', l)['sd_over_seeds']:.3f}", ci(g("loss A1-in", l)), ci(g("loss A1-out", l))] for l in L.LINKS])
    F = json.load(open(L.RES / "choices.json"))["failed_baselines"]; arms = ("N0", "N1", "T4") + L.BASELINES
    for b in ("ISIC 2018", "ISIC 2019, bias 1"):
        A = [a for a in arms if rows(S, "3", benchmark=b, quantity=f"{a}, mean of five splits")]; h = lambda a, x: ci(([r for r in rows(S, "3", benchmark=b) if r["quantity"].endswith(f"{a} - {x}, mean of five splits") or r["quantity"].endswith(f"{a} (erasure alone) - {x}, mean of five splits")] or [None])[0], s="+") if x in L.BASELINES else ""
        o += [f"### Part 3: {b}, reversed test sets [95 % interval]", ""] + grid(["Label", "Method", "AUROC, mean of five splits", *(f"Split {k}" for k in range(1, 6)), "N1 minus this", "T4 minus this", "This minus N0"], [["*", a, ci(one(S, "3", benchmark=b, quantity=f"{a}, mean of five splits")), *(f"{one(S, '3', benchmark=b, quantity=f'{a}, split {k}')['estimate']:.3f}" for k in range(1, 6)), h("N1", a), h("T4", a), ci(one(S, "3", benchmark=b, quantity=f"{a} - N0, mean of five splits"), s="+") if a in L.BASELINES else ""] for a in A])
    if F: o += ["Not fitted by their rule: " + "; ".join(f"{k}: {v}" for k, v in F.items()), ""]
    E = [L.ENAME[e] for e in L.ENCODERS]; q = [r["quantity"] for r in rows(S, "4", encoder=E[0])]; m = lambda x, e: [r for r in rows(S, "4", encoder=e) if r["quantity"].replace("C5: ", "") == x.replace("C5: ", "")][0]
    o += ["### Part 4: natural hair, ISIC 2019, weighted for source, lesion area, age, sex and body site [95 % interval]", "", f"**Folds that failed the balance rule: {len(B['failed_folds'])} of 5.** These rows are descriptive only.", ""] + grid(["Label", "Quantity", *E], [["*", x.replace("C5: ", ""), *(ci(m(x, e)) for e in E)] for x in q])
    d = pd.read_csv(L.RES / "balance.csv"); d["place"] = d.set.map({"train_inside": "training, hair inside", "train_outside": "training, hair outside", "rev_inside": "reversed test, hair inside", "rev_outside": "reversed test, hair outside"}); d = d[d.place.notna()]; z = d.groupby(["place", "y", "variable"])[["largest_before", "largest_after"]].max(); G = [["*", s, "melanoma" if y else "other", *(f"{z.loc[(s, y, v), 'largest_before']:.2f} → {z.loc[(s, y, v), 'largest_after']:.2f}" for v in L.VARS)] for s in dict.fromkeys(d.place) for y in (0, 1)]
    o += ["### Part 4: largest absolute standardised difference between images with and without hair, over the five folds (before → after weighting; limit 0.15)", ""] + grid(["Label", "Set", "Class", "Source", "Lesion area", "Age", "Sex", "Body site"], G); return "\n".join(o)


def build(S, out): f = lambda key: pd.DataFrame([{"part": p, **r} for p in PARTS for r in S[p][key]]); f("rows").to_csv(out / "results.csv", index=False); f("per_fold").to_csv(out / "per_fold.csv", index=False); (out / "tables.md").write_text(tables(S)); return [out / n for n in ("results.csv", "per_fold.csv", "tables.md")]


def files(root): return sorted(f for f in subprocess.run(["git", "ls-files", *PLACES], cwd=root, capture_output=True, text=True, check=True).stdout.split("\n") if f and f != MAN.relative_to(L.ROOT).as_posix())


def manifest(): F = files(L.ROOT); MAN.write_text(json.dumps({"files": {f: sha(L.ROOT / f) for f in F}}, indent=1)); print("MANIFEST", len(F), "files")


def rebuilt():
    import tempfile
    with tempfile.TemporaryDirectory() as t: F = build(stats(), Path(t)); assert all(f.read_bytes() == (L.RES / f.name).read_bytes() for f in F)
    assert (L.RES / "tables.md").read_text().strip() in (L.DOC / "REPORT.md").read_text(); print("IDENTICAL tables rebuilt, and the report contains them")


def clone(d):
    import tempfile; c = Path(d).resolve(); assert str(c) != "/workspace/Where_shortcut_sits", "that is the working copy"; M = json.load(open(c / MAN.relative_to(L.ROOT)))["files"]; F = files(c); assert set(F) == set(M), set(F) ^ set(M); bad = [f for f in F if sha(c / f) != M[f]]; assert not bad, bad; print("HASHES_OK", len(F), "files")
    with tempfile.TemporaryDirectory() as t:
        g = Path(t) / "guard.py"; g.write_text(GUARD); H = c / PLACES[0]; J = [(H / "fc_run.py", "verify", "1"), (H / "fc_run.py", "verify", "2"), (H / "fc_run.py", "verify", "3"), (H / "fc_run.py", "draws4"), (H / "fc_report.py", "rebuilt")]; ok = True
        for i in range(0, len(J), 3):
            P = [subprocess.Popen([sys.executable, str(g), *map(str, a)], cwd=c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for a in J[i:i + 3]]
            for p in P: s = p.communicate()[0]; print(s[-500:]); ok &= p.returncode == 0
    assert ok; print("CLONE_OK, private files blocked")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "tables": build(stats(), L.RES); print((L.RES / "tables.md").read_text())
    else: {"manifest": manifest, "clone": clone, "rebuilt": rebuilt}[a[0]](*a[1:])
