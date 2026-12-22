"""A74 Step 5: statistics and tables from the saved private predictions only (no fit).
    python lc_report.py stats HIBA    one dataset -> private stats_HIBA.json      python lc_report.py write    results/ + REPORT tables
    python lc_report.py verify HIBA   recompute from the predictions and compare with the stored statistics (identical or it fails)"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lc
METRICS = ("auroc", "bacc", "sensitivity", "specificity")


def tables(boot, P, n=lc.N_BOOT, min_valid=lc.MIN_VALID):
    """P: long prediction table of one dataset.  Returns {'rows': [...], 'per_fold': [...], 'h1', 'h2', 'uninformative'}."""
    ref = None; pr, folds = {}, []
    for (c, v), g in P.groupby(["classifier", "version"], sort=False):
        L = []
        for k in range(lc.K_FOLDS):
            q = g[g.fold == k]; key = q[["image", "group", "label"]].astype(str).to_numpy(); assert len(set(q.image)) == len(q); L.append((q[["p0", "p1"]].to_numpy(float), key, q.label.to_numpy().astype(int), q.group.astype(str).to_numpy()))
        if ref is None: ref = [x[1] for x in L]; folds = [(x[2], x[3]) for x in L]
        assert all((a == x[1]).all() for a, x in zip(ref, L)), "test rows differ between classifiers"; pr[(c, v)] = [x[0] for x in L]
    R = lc.analyse(boot, pr, folds, n); rows, pf = [], []; ci = lambda d: dict(zip(("lo95", "hi95", "n_valid"), lc.interval(d, 95)))
    for (met, c, v), val in R["point"].items(): rows.append({"label": "*", "kind": "metric", "quantity": met, "classifier": c, "version": v, "estimate": val, **ci(R["draws"][(met, c, v)])})
    for q, val in R["contrast"].items():
        d = R["contrast_draws"][q]; r = {"label": "*", "kind": "loss" if q.startswith("loss") else "hypothesis", "quantity": q, "classifier": q[5:] if q.startswith("loss") else "", "version": "outside - inside", "estimate": val, **ci(d)}
        if q in ("I", "H2"): w = lc.verdict(d, min_valid); r.update(lo975=w["lo"], hi975=w["hi"], verdict=w["verdict"])
        rows.append(r)
    A = lambda c, v: (R["point"][("auroc", c, v)], R["draws"][("auroc", c, v)]); (bi, dbi), (ni, dni) = A("A1-in", "inside"), A("A1-in", "neutral_inside")
    rows.append({"label": "*", "kind": "contrast", "quantity": "auroc neutral inside - black inside", "classifier": "A1-in", "version": "inside", "estimate": ni - bi, **ci(dni - dbi)})
    h1 = next(r for r in rows if r["quantity"] == "I"); h2 = next(r for r in rows if r["quantity"] == "H2"); h1["label"] = "pre-registered"; h1["quantity"] = "H1: I = loss(A1-in) - loss(A1-out)"; h2["quantity"] = "H2: loss(A1-in) - loss(T4)"
    if h1["verdict"] == "pass": h2["label"] = "pre-registered"
    else: h2["verdict"] = "not tested (H1 not passed)"
    for j in range(len(folds)):
        for (met, c, v), val in R["per_fold"].items(): pf.append({"label": "*", "fold": j, "quantity": met, "classifier": c, "version": v, "value": val[j]})
        for q, val in R["contrast_per_fold"][j].items(): pf.append({"label": "*", "fold": j, "quantity": q, "classifier": "", "version": "outside - inside", "value": val})
    un = [c for c in ("A1-in", "A1-out") if next(r for r in rows if r["quantity"] == "auroc" and r["classifier"] == c and r["version"] == "clean")["lo95"] <= 0.5]
    return {"rows": rows, "per_fold": pf, "h1": h1["verdict"], "h2": h2["verdict"], "uninformative": un}


def compute(ds): m = lc.cpu_mods(); m.torch.set_num_threads(6); return tables(m.boot, pd.read_csv(lc.PRIV / ds / "predictions.csv.gz", dtype={"image": str, "group": str}))


def fmt(r, a="lo95", b="hi95"): return f"{r['estimate']:.3f} [{r[a]:.3f}, {r[b]:.3f}]"


def write():
    allr, allf, cnt, md, h1 = [], [], [], [], {}
    for ds in lc.DATASETS:
        a, b = (json.load(open(lc.PRIV / ds / f"prep_{x}.json")) for x in ("table", "place"))
        rg = json.load(open(lc.PRIV / ds / "prep_regroup.json")); mel = sum(v["melanoma"] for v in rg["folds_all"].values())
        cnt += [{"dataset": ds, "fold": "", **c} for c in a["counts"]] + [{"dataset": ds, "fold": "", "step": "groups sharing a lesion ID merged (addendum 1)", "images": rg["images"], "melanoma": mel, "groups": rg["groups_after"]}] + [{"dataset": ds, "fold": "", "step": s, "images": n} for s, n in (("empty (or full-frame) mask", b["empty_mask"]), ("outside placement not feasible", b["outside_not_feasible"]), ("inside placement not feasible", b["inside_not_feasible"]))]
        cnt.append({"dataset": ds, "fold": "", "step": "4 feasible placements (eligible)", **{k: b["feasible"][k] for k in ("images", "melanoma", "groups")}, "marked": b["feasible"]["marked_test"]})
        cnt += [{"dataset": ds, "fold": k, "step": "test fold", "images": v["test_images"], "melanoma": v["test_melanoma"], "groups": v["test_groups"], "marked": v["test_marked"]} for k, v in b["folds"].items()]
        if not b["support_ok"]: h1[ds] = "insufficient support"; md.append(f"### {ds}\n\nStopped before any fit: insufficient support ({b['support_melanoma_per_test_fold']} melanoma images per test fold).\n"); continue
        S = json.load(open(lc.PRIV / f"stats_{ds}.json")); h1[ds] = S["h1"]; allr += [{"dataset": ds, **r} for r in S["rows"]]; allf += [{"dataset": ds, **r} for r in S["per_fold"]]
        g = lambda q, c=None, v=None: next(r for r in S["rows"] if r["quantity"].startswith(q) and (c is None or r["classifier"] == c) and (v is None or r["version"] == v)); f = b["feasible"]; i, h = g("H1"), g("H2")
        md.append("\n".join([f"### {ds}\n", f"{f['images']:,} images, {f['melanoma']} melanomas, {f['groups']:,} groups, {f['marked_test']:,} marked test images. Images without a patient ID: {f['no_patient_id']:,} of {f['images']:,}" + ("; patient separation cannot be guaranteed for them.\n" if f['no_patient_id'] else ".\n"),
            "| Label | Classifier | AUROC, disc outside | AUROC, disc inside | AUROC, clean | Location loss (outside − inside) |", "|---|---|---|---|---|---|",
            *[f"| * | {c} | {fmt(g('auroc', c, 'outside'))} | {fmt(g('auroc', c, 'inside'))} | {fmt(g('auroc', c, 'clean'))} | {fmt(g('loss ' + c))} |" for c in ("A1-in", "A1-out", "T4", "T0")], "",
            "| Label | Test | Estimate | 97.5 % interval | Valid draws | Result |", "|---|---|---|---|---|---|",
            *[f"| {r['label']} | {r['quantity']} | {r['estimate']:.3f} | [{r['lo975']:.3f}, {r['hi975']:.3f}] | {r['n_valid']:,} | {r['verdict']} |" for r in (i, h)], "",
            f"* Neutral minus black disc, inside, A1-in: {fmt(g('auroc neutral'))}. Informativeness: {'**uninformative** (' + ', '.join(S['uninformative']) + ')' if S['uninformative'] else 'the 95 % intervals of both A1 clean AUROCs stay above 0.5'}.\n",
            "| Label | Classifier | Version | Balanced accuracy | Sensitivity | Specificity (all at 0.5) |", "|---|---|---|---|---|---|",
            *[f"| * | {c} | {v.replace('_', ' ')} | {fmt(g('bacc', c, v))} | {fmt(g('sensitivity', c, v))} | {fmt(g('specificity', c, v))} |" for c in lc.CLF for v in lc.VERSIONS if any(r["quantity"] == "bacc" and r["classifier"] == c and r["version"] == v for r in S["rows"])], "",
            "| Label | Fold | I | loss A1-in | loss A1-out | loss T4 |", "|---|---|---|---|---|---|",
            *[f"| * | {k} | " + " | ".join(f"{next(r['value'] for r in S['per_fold'] if r['fold'] == k and r['quantity'] == q):.3f}" for q in ("I", "loss A1-in", "loss A1-out", "loss T4")) + " |" for k in range(lc.K_FOLDS)], ""]))
    lc.RES.mkdir(parents=True, exist_ok=True); pd.DataFrame(cnt).to_csv(lc.RES / "counts.csv", index=False)
    if allr: pd.DataFrame(allr).to_csv(lc.RES / "results.csv", index=False); pd.DataFrame(allf).to_csv(lc.RES / "per_fold.csv", index=False)
    (lc.PRIV / "report_tables.md").write_text("\n".join(md)); print("OVERALL:", lc.overall_wording(h1), h1); print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        o = lc.PRIV / f"stats_{sys.argv[2]}.json"; assert not o.exists(), f"{o} exists"; o.write_text(json.dumps(compute(sys.argv[2]), indent=1)); print("STATS_DONE", sys.argv[2], flush=True)
    elif sys.argv[1] == "verify":
        a, b = json.loads(json.dumps(compute(sys.argv[2]))), json.load(open(lc.PRIV / f"stats_{sys.argv[2]}.json")); assert json.dumps(a) == json.dumps(b), "regenerated statistics differ"; print("VERIFY_IDENTICAL", sys.argv[2], len(a["rows"]), "rows", flush=True)
    else: write()
