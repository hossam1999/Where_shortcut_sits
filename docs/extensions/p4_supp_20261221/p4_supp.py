"""P4 supplementary paired degradation analysis (post hoc, exploratory). T4-9-Z vs clean WZ on the saved P4 BCN nine-class predictions.
Reuses the original P4 evaluator (eval_bcn.run: equal split means over rs0-rs4, crossed re-split x lesion bootstrap, 10,000 draws, seed
20261221, identical draws for all arms and views). CPU only; no inference. Paths come from environment variables (no machine paths here):
  OVN_DIR = overnight study directory (code/eval_bcn.py, preds/p4/pred_rs*.npz, INVENTORY_SHA256.txt)
  BCN_CSV = BCN20000 metadata table (image, lesion_id, label) ; REPL_DIR = replication scripts (v7l_p1/common.py, boot.py)
  OUT_DIR = output directory
Stages: preflight | run"""
import os, sys, json, time, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd
O = Path(os.environ["OVN_DIR"]); OUT = Path(os.environ["OUT_DIR"]); sys.path.insert(0, str(O / "code"))
import eval_bcn as E
SPL = ["rs0", "rs1", "rs2", "rs3", "rs4"]; A, B_ = "T4-9-Z", "WZ"; COND = ("clean", "inside", "outside"); MEL, SCC = 0, 1
PUBLISHED = {"T4-9-Z": (0.675765242618152, 0.6713864843050196), "WZ": (0.6752247248399611, 0.6443413368614147)}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def j(rec):
    with open(OUT / "journal.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}, default=str) + "\n")


def load():
    return [dict(np.load(O / f"preds/p4/pred_{s}.npz", allow_pickle=False)) for s in SPL]


def preflight():
    inv = {l.split()[1][2:]: l.split()[0] for l in open(O / "INVENTORY_SHA256.txt") if l.strip()}
    for p in [f"preds/p4/pred_{s}.npz" for s in SPL] + ["code/eval_bcn.py", "code/p4_eval.py", "agg/p4_results.json"]: assert sha(O / p) == inv[p], p
    sys.path.insert(0, str(Path(os.environ["REPL_DIR"]) / "v7l_p1")); import common
    d = pd.read_csv(os.environ["BCN_CSV"]); lab = dict(zip(d.image.astype(str), d.label)); les = dict(zip(d.image.astype(str), d.lesion_id.astype(str)))
    assert d.groupby("label").diagnosis.agg(lambda s: s.value_counts().index[0]).tolist()[:2] == ["melanoma", "squamous cell carcinoma"]
    fold_of = common.fold_ids(d); names = d.image.astype(str).to_numpy(); D = load(); rec = {"splits": []}
    for s, z in zip(SPL, D):
        ids = z["ids"].astype(str); te = set(names[common.split_idx(d, fold_of, s)["test"]]); m = z["marked"].astype(bool)
        assert len(set(ids)) == len(ids) and set(ids) <= te, "split membership"
        assert (z["y"] == np.array([lab[i] for i in ids])).all() and (z["lesion"].astype(str) == np.array([les[i] for i in ids])).all()
        for a in (A, B_):
            for c in COND: assert z[f"{a}|{c}"].shape == (len(ids), 9) and np.isfinite(z[f"{a}|{c}"]).all() and np.allclose(z[f"{a}|{c}"].sum(1), 1, atol=1e-6)
            for c in ("inside", "outside"): assert np.array_equal(z[f"{a}|{c}"][~m], z[f"{a}|clean"][~m]), "unmarked rows must be unchanged"
        rec["splits"].append({"split": s, "n": int(len(ids)), "n_marked": int(m.sum()), "n_lesions": int(len(set(z["lesion"])))})
    one = lambda z: E.torch.ones(1, len(z["y"]), dtype=E.torch.float64)
    pt = {f"{a}|{c}": float(np.mean([E.metrics(z["y"], z[f"{a}|{c}"], one(z))["wf1"][0] for z in D])) for a in (A, B_) for c in COND}
    for a, (cl, wo) in PUBLISHED.items():
        got_w = min(pt[f"{a}|inside"], pt[f"{a}|outside"]); assert pt[f"{a}|clean"] == cl and got_w == wo, (a, pt[f"{a}|clean"], got_w)
    rec["recomputed_wf1"] = pt; rec["published_match"] = "exact (float equality)"; (OUT / "agg/preflight.json").write_text(json.dumps(rec, indent=1))
    j({"event": "preflight PASS", "recomputed": pt}); print(json.dumps(rec)[:1200])


def run():
    D = load(); arms = [f"{a}|{c}" for a in (A, B_) for c in COND]; rng = np.random.default_rng(E.SEED); t0 = time.time()
    pt, per, acc, names = E.run(D, arms, True, rng)
    def worst(src, a, m): return np.minimum(src[f"{a}|inside"][m], src[f"{a}|outside"][m]) if isinstance(src[f"{a}|inside"][m], np.ndarray) else min(src[f"{a}|inside"][m], src[f"{a}|outside"][m])
    def drop(src, a, m, kind):
        if kind == "worst": return src[f"{a}|clean"][m] - worst(src, a, m)
        return src[f"{a}|clean"][m] - src[f"{a}|{kind}"][m]
    def summ(x, bonf=None):
        ok = np.isfinite(x); u = x[ok]; r = {"usable_draws": int(ok.sum()), "tail_le0": int((u <= 0).sum()), "tail_ge0": int((u >= 0).sum())}
        if len(u) >= 9900:
            r["ci95"] = np.percentile(u, [2.5, 97.5]).tolist(); r["excludes_zero_95"] = bool(r["ci95"][0] > 0 or r["ci95"][1] < 0)
            if bonf: q = 100 * 0.05 / (2 * bonf); r[f"ci_bonf{bonf}"] = np.percentile(u, [q, 100 - q]).tolist(); r["excludes_zero_bonf"] = bool(r[f"ci_bonf{bonf}"][0] > 0 or r[f"ci_bonf{bonf}"][1] < 0)
        else: r["interval_status"] = "fewer than 9,900 usable draws (original rule)"
        return r
    rows = {}
    for a in (A, B_):
        rows[a] = {"clean": pt[f"{a}|clean"]["wf1"], "inside": pt[f"{a}|inside"]["wf1"], "outside": pt[f"{a}|outside"]["wf1"], "worst": worst(pt, a, "wf1"), "degradation": drop(pt, a, "wf1", "worst"),
                   "worst_position": "inside" if pt[f"{a}|inside"]["wf1"] <= pt[f"{a}|outside"]["wf1"] else "outside"}
    red_pt = rows[B_]["degradation"] - rows[A]["degradation"]; red_bs = drop(acc, B_, "wf1", "worst") - drop(acc, A, "wf1", "worst")
    split_est = []
    for s, p in zip(SPL, per):
        q = {k: {m: float(v[m][0]) for m in names} for k, v in p.items()}
        dA, dB = drop(q, A, "wf1", "worst"), drop(q, B_, "wf1", "worst"); split_est.append({"split": s, "drop_T4-9-Z": dA, "drop_WZ": dB, "reduction": dB - dA})
    main = {"endpoint": "reduction in worst-position weighted-F1 degradation, Drop(WZ) - Drop(T4-9-Z)", "point": red_pt, **summ(red_bs),
            "relative_reduction_pct_descriptive": 100 * red_pt / rows[B_]["degradation"], "split_estimates": split_est}
    sec_def = {"inside_wf1": ("wf1", "inside"), "outside_wf1": ("wf1", "outside"), "worst_bacc": ("bacc", "worst"), "worst_macro_f1": ("macro_f1", "worst"),
               "worst_recall_melanoma": (f"recall_{MEL}", "worst"), "worst_recall_scc": (f"recall_{SCC}", "worst")}
    sec = {}
    for k, (m, kind) in sec_def.items():
        sec[k] = {"drop_T4-9-Z": drop(pt, A, m, kind), "drop_WZ": drop(pt, B_, m, kind), "reduction": drop(pt, B_, m, kind) - drop(pt, A, m, kind),
                  **summ(drop(acc, B_, m, kind) - drop(acc, A, m, kind), bonf=6)}
    clean = {m: {"T4-9-Z": pt[f"{A}|clean"][m], "WZ": pt[f"{B_}|clean"][m], "diff_T4-9-Z_minus_WZ": pt[f"{A}|clean"][m] - pt[f"{B_}|clean"][m], **summ(acc[f"{A}|clean"][m] - acc[f"{B_}|clean"][m])}
             for m in ("wf1", "bacc", "macro_f1", f"recall_{MEL}", f"recall_{SCC}")}
    worstd = {m: {"diff_T4-9-Z_minus_WZ": worst(pt, A, m) - worst(pt, B_, m), **summ(worst(acc, A, m) - worst(acc, B_, m))} for m in ("wf1",)}
    out = {"status": "POST HOC, EXPLORATORY (supplementary to P4; no confirmatory claim)", "rows": rows, "main": main, "secondary_degradation": sec, "clean_differences": clean,
           "worst_wf1_difference": worstd, "settings": {"draws": E.B, "seed": E.SEED, "resampling": "crossed re-split x lesion bootstrap (eval_bcn.run), equal split means, shared lesion weights, identical draws all arms/views",
           "worst_position": "per-draw minimum of split-averaged inside/outside metric (original P4 order)", "min_usable_draws": 9900, "classes": "BCN nine-class; 0 = melanoma, 1 = SCC",
           "undefined": "original eval_bcn/boot handling (macro-F1: absent class counts 0; recall undefined -> NaN draw excluded)"}, "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(OUT / "agg/p4_supp_results.json", "w"), indent=1, default=float)
    t = pd.DataFrame([{"model": a, **{k: rows[a][k] for k in ("clean", "inside", "outside", "worst", "degradation")}, "reduction_vs_WZ": (red_pt if a == A else 0.0),
                       "paired_ci95": (main["ci95"] if a == A else "")} for a in (A, B_)]); t.to_csv(OUT / "agg/p4_supp_table.csv", index=False)
    pd.DataFrame([{"contrast": k, **{kk: (vv if not isinstance(vv, list) else "; ".join(f"{x:.6f}" for x in vv)) for kk, vv in v.items()}} for k, v in sec.items()]).to_csv(OUT / "agg/p4_supp_secondary.csv", index=False)
    j({"event": "P4 supplementary evaluated", "reduction": red_pt, "ci95": main.get("ci95"), "seconds": out["seconds"]})
    print(json.dumps({"rows": rows, "main": {k: v for k, v in main.items()}, "secondary": sec, "clean": clean, "worst": worstd}, indent=1, default=float))


if __name__ == "__main__": {"preflight": preflight, "run": run}[sys.argv[1]]()
