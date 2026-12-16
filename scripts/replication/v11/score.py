"""v11 confirmation (docs/PREREGISTRATION_V11.md). Each command scores once: a `<name>.started` marker is written before any test
prediction is computed (refuses re-runs), predictions are saved, then the analysis, then `<name>.done` last.
    score  T1-T5 for A (primary) and the controls G, L, P+L, A-small, G+Lm, G+Lz; T3 G-source sensitivity (P27 copies); T2 / T3
           W-F1-selection sensitivity for A. Holm once over A's gate-reproduced T1-T3 comparisons.
    loc    E5 PAD location re-run (primary robustness: A vs the refitted PanDerm probe, inside reversed AUROC) and the E2 BCN protocol."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "v8"), str(HERE.parent / "v7l_p1")]
import v11 as V
import common as C, boot

RES = V.RES; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
CONTROLS = ("G", "L", "P+L", "A-small", "G+Lm", "G+Lz")


def frozen():
    f = json.load(open(RES / "frozen.json")); return float(f["alpha"])


def start(name):
    m = MARK / f"{name}.started"
    if m.exists(): print("REFUSED: already started", name, flush=True); sys.exit(2)
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def done(name): (MARK / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o])); r = np.empty_like(p); r[o] = adj; return r


def acc_row(r):
    """FoldBoot 'err' contrast -> accuracy contrast (negate the difference, reverse and negate the bounds)."""
    e = r["err"]; return {"val_a": 1 - e["val_a"], "val_b": 1 - e["val_b"], "diff": -e["diff"], "lo": -e["hi"], "hi": -e["lo"],
                          "lo95": -e["hi95"], "hi95": -e["lo95"], "p": e["p"]}


def blocks_for(arms, b):
    return {a: V.ARMS[a][0](b) for a in arms}


def fit_arms(arms, b, y, idx, alpha, metric, sets, log, tag, q=None):
    """For each arm: C on idx['val'] by `metric`, then probabilities on every set in `sets` ({name: row index or (blocks, rows)})."""
    out = {}
    for a in arms:
        bl = V.ARMS[a][0](b); m, Cc, s = V.fit_select(bl, y, idx, alpha, a, metric)
        out[a] = {k: m.predict_proba([x[r] for x in bl]) for k, r in sets.items()}
        log.append({"test": tag, "arm": a, "alpha": alpha if V.ARMS[a][1] else "", "C": Cc, "metric": metric, "val": s, "converged": m.converged,
                    "n_iter": m.n_iter, "message": m.message})
        print(tag, log[-1], flush=True)
    return out


def have_P(tag):
    V8 = V._v8()
    try: V8._source(tag, "pd", "whole"); return True
    except FileNotFoundError: return False


def score():
    import e6, e7
    alpha = frozen(); start("T1-T5"); log, rows, sc = [], [], []
    G6 = json.load(open(C.RES / "e6_gate.json")); G7 = pd.read_csv(C.RES / "e7_gate.csv")
    arms_all = ("A",) + CONTROLS
    # ---------------- T1: HAM_clean, their split, W-F1 vs PanDerm's probe (gate output)
    h = pd.read_csv(e6.CSV); names = list(h.image); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy()
    b = {"G": V.G("ham", names), "L": V.L("ham", names)}; arms = arms_all if have_P("ham") else tuple(a for a in arms_all if a != "P+L")
    if have_P("ham"): b["P"] = V.P("ham", names)
    i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}
    Pr = fit_arms(arms, b, Y, i, alpha, "wf1", {"test": i["test"]}, log, "T1")
    gp = [p for p in sorted(e6.OUT.rglob("*.csv")) if "probability_class_0" in open(p).readline()]; assert len(gp) == 1, gp
    g = pd.read_csv(gp[0]); g["image"] = g.filename.astype(str).str.split("/").str[-1]; g = g.set_index("image").loc[np.array(names)[i["test"]]]
    assert (g.true_label.to_numpy() == Y[i["test"]]).all(); Pg = g[[f"probability_class_{c}" for c in range(7)]].to_numpy()
    FB = boot.FoldBoot([(Y[i["test"]], les[i["test"]])])
    for a in arms:
        r = FB.contrast([Pr[a]["test"]], [Pg], alpha=0.05)
        rows.append({"test": "T1", "dataset": "HAM10000", "comparator": "PanDerm-L linear probe (their code)", "arm": a, "metric": "wf1",
                     "gate_reproduced": bool(G6["reproduced_0.05"]), **r["wf1"]})
        sc.append(pd.DataFrame({"test": "T1", "arm": a, "image": np.array(names)[i["test"]], "cluster": les[i["test"]], "label": Y[i["test"]], **{f"p{c}": Pr[a]["test"][:, c] for c in range(7)}}))
    # ---------------- T2 / T3: DermLIP LP splits, accuracy vs both DermLIP probes
    md27 = pd.read_csv(V._v8().P27.W / "table.csv")
    for test, ds in (("T2", "HAM"), ("T3", "PAD")):
        if ds == "HAM":
            d, _ = e7.ham_frame(); nm = list(d.image); clus = d.lesion_id.to_numpy(); b = {"G": V.G("ham", nm), "L": V.L("ham", nm)}
            if have_P("ham"): b["P"] = V.P("ham", nm)
        else:
            d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; nm = list(d.image); assert set(nm) <= set(md27.img_id)
            clus = d.image.str.split("_").str[1].to_numpy(); b = {"G": V.G("pad_e7", nm), "L": V.L("pad", nm), "G27": V.G("pad_p27", nm)}
            if have_P("pad"): b["P"] = V.P("pad", nm)
        y = d.label.to_numpy(); K = int(y.max()) + 1; i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
        arms = tuple(a for a in arms_all if a != "P+L" or "P" in b)
        Pr = fit_arms(arms, b, y, i, alpha, "acc", {"test": i["test"]}, log, test)
        Pr["A|wf1-selection"] = fit_arms(("A",), b, y, i, alpha, "wf1", {"test": i["test"]}, log, test + " wf1-selection")["A"]
        if ds == "PAD":
            b2 = dict(b, G=b["G27"]); Pr["A|G from P27 copies"] = fit_arms(("A",), b2, y, i, alpha, "acc", {"test": i["test"]}, log, test + " G=P27")["A"]
        tn = np.array(nm)[i["test"]]; FB = boot.FoldBoot([(y[i["test"]], clus[i["test"]])])
        for mo in e7.MODELS:
            Pd = e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), tn); rep = bool(G7[(G7.dataset == ds) & (G7.model == mo)]["reproduced_0.05"].iloc[0])
            for a in Pr:
                r = FB.contrast([Pr[a]["test"]], [Pd], alpha=0.05)
                rows.append({"test": test, "dataset": ds, "comparator": f"{mo} linear probe (their code)", "arm": a, "metric": "accuracy", "gate_reproduced": rep, **acc_row(r)})
            sc.append(pd.DataFrame({"test": test, "arm": mo, "image": tn, "cluster": clus[i["test"]], "label": y[i["test"]], **{f"p{c}": Pd[:, c] for c in range(K)}}))
        v8s = pd.read_csv(C.ROOT / "results/v8/confirmation_scores.csv.gz"); v8s = v8s[(v8s.test == test) & (v8s.arm == "v8")].set_index("image").loc[tn]
        P8 = v8s[[f"p{c}" for c in range(K)]].to_numpy()
        for a, bb in (("A", "G"), ("A", "L"), ("A", "v8")):                                   # incremental contrasts (reported)
            r = FB.contrast([Pr[a]["test"]], [P8 if bb == "v8" else Pr[bb]["test"]], alpha=0.05)
            rows.append({"test": test, "dataset": ds, "comparator": f"{bb} (incremental)", "arm": a, "metric": "accuracy", "gate_reproduced": None, **acc_row(r)})
        for a in Pr:
            sc.append(pd.DataFrame({"test": test, "arm": a, "image": tn, "cluster": clus[i["test"]], "label": y[i["test"]], **{f"p{c}": Pr[a]["test"][:, c] for c in range(K)}}))
    # ---------------- T4: HAM five lesion-disjoint re-splits vs PanDerm's probe refitted (R0)
    from sklearn.model_selection import StratifiedGroupKFold
    h = pd.read_csv(e6.CSV); names = list(h.image); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy()
    b = {"G": V.G("ham", names), "L": V.L("ham", names)}
    if have_P("ham"): b["P"] = V.P("ham", names)
    arms = tuple(a for a in arms_all if a != "P+L" or "P" in b); Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); fo = np.empty(len(h), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(h)), Y, les)): fo[te] = f
    pr = {a: [] for a in arms + ("R0",)}; folds = []
    for k in range(5):
        i = {"test": np.flatnonzero(fo == k), "val": np.flatnonzero(fo == (k + 1) % 10), "train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10))}
        folds.append((Y[i["test"]], les[i["test"]])); P_ = fit_arms(arms, b, Y, i, alpha, "wf1", {"test": i["test"]}, log, f"T4_rs{k}")
        P_["R0"] = C.probe(Lp[i["train"]], Y[i["train"]], {"test": Lp[i["test"]]})
        for a in pr:
            pr[a].append(P_[a]["test"]); sc.append(pd.DataFrame({"test": "T4", "split": f"rs{k}", "arm": a, "image": np.array(names)[i["test"]], "cluster": les[i["test"]], "label": Y[i["test"]], **{f"p{c}": P_[a]["test"][:, c] for c in range(7)}}))
    FB = boot.FoldBoot(folds)
    for a in arms:
        r = FB.contrast(pr[a], pr["R0"], alpha=0.05); rows.append({"test": "T4", "dataset": "HAM10000", "comparator": "PanDerm probe refitted (R0)", "arm": a, "metric": "wf1", "gate_reproduced": None, **r["wf1"]})
    # ---------------- T5: BCN test folds vs R0 (E1)
    df = C.load_df(); fo = C.fold_ids(df); names = list(df.image); Yb = df.label.to_numpy(); K = int(Yb.max()) + 1
    b = {"G": V.G("bcn", names), "L": V.L("bcn", names), "P": V.P("bcn", names)}; E1 = pd.read_csv(C.ROOT / "results/v7l_p1/e1_scores.csv.gz")
    pr = {a: [] for a in arms_all + ("R0",)}; folds = []
    for k in range(5):
        i = C.split_idx(df, fo, f"rs{k}"); folds.append((Yb[i["test"]], df.lesion_id.to_numpy()[i["test"]]))
        P_ = fit_arms(arms_all, b, Yb, i, alpha, "wf1", {"test": i["test"]}, log, f"T5_rs{k}")
        e = E1[(E1.arm == "R0") & (E1.split == f"rs{k}")].set_index("image").loc[np.array(names)[i["test"]]]; P_["R0"] = {"test": e[[f"p{c}" for c in range(K)]].to_numpy()}
        for a in pr:
            pr[a].append(P_[a]["test"])
            if a != "R0": sc.append(pd.DataFrame({"test": "T5", "split": f"rs{k}", "arm": a, "image": np.array(names)[i["test"]], "cluster": df.lesion_id.to_numpy()[i["test"]], "label": Yb[i["test"]], **{f"p{c}": P_[a]["test"][:, c] for c in range(K)}}))
    FB = boot.FoldBoot(folds)
    for a in arms_all:
        r = FB.contrast(pr[a], pr["R0"], alpha=0.05); rows.append({"test": "T5", "dataset": "BCN20000", "comparator": "R0 (E1)", "arm": a, "metric": "wf1", "gate_reproduced": None, **r["wf1"]})
    pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False); pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False)
    (MARK / "T1-T5.predictions_saved").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    # ---------------- decision: Holm once over A's gate-reproduced T1-T3 comparisons
    R = pd.DataFrame(rows); fam = (R.arm == "A") & R.test.isin(["T1", "T2", "T3"]) & (R.gate_reproduced == True) & ~R.comparator.str.contains("incremental")
    R["family"] = fam; R["p_holm"] = np.nan; R.loc[fam, "p_holm"] = holm(R.loc[fam, "p"])
    R["verdict"] = "reported"
    R.loc[fam, "verdict"] = np.where((R.loc[fam, "diff"] > 0) & (R.loc[fam, "p_holm"] < 0.05), "beaten", "not beaten")
    R.loc[(R.arm == "A") & R.test.isin(["T1", "T2", "T3"]) & (R.gate_reproduced == False), "verdict"] = "descriptive (gate not reproduced)"
    R["p_display"] = np.where(R.p == 0, "< 1e-4", R.p.round(4).astype(str))
    R.to_csv(RES / "confirmation.csv", index=False); done("T1-T5")
    print(R[R.arm == "A"].to_string(), flush=True)
    print("V11_SUCCESS" if fam.any() and (R.loc[fam, "verdict"] == "beaten").all() else "V11_NOT_ALL_BEATEN", flush=True)


def loc():
    """E5 PAD (primary robustness, inside reversed AUROC, A vs refitted PanDerm probe) and E2 BCN (reported); C by AUROC on the
    training-environment validation."""
    V8 = V._v8(); alpha = frozen(); start("location"); log, rows, sc = [], [], []; arms = ("A", "G", "L")
    # ---------------- E5 PAD
    need, d = V8.pad_loc_needed(); md = pd.read_csv(V8.P27.W / "table.csv"); gi = {n: i for i, n in enumerate(md.img_id)}
    pi = np.load(V8.P27.W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}; L0 = np.load(V8.P27.W / "lp.npy").astype(np.float32)
    nm = d.img_id.to_numpy(); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    pres = {s: (d.present_e5 if s == "val" else d.present).to_numpy()[idx[s]] for s in idx}; pt = d.patient_id.to_numpy()
    base = {"G": V.G("pad_p27", list(nm)), "L": V.L("pad", list(nm))}; out = {}
    v8l = pd.read_csv(C.ROOT / "results/v8/location_scores.csv.gz"); v8l = v8l[(v8l.test == "PAD_E5") & (v8l.arm == "v8L")]
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(V8.FE8 / f"padloc_{v}_names.csv").name); dsc = {"G": V.G(f"padloc_{v}", nn), "L": V.L(f"padloc_{v}", nn)}; pos = {n: j for j, n in enumerate(nn)}
        Ld = np.load(V8.P27.W / f"loc_lp_{v}.npy").astype(np.float32)
        def blk(s, disc=True):
            r = idx[s]; o = {}
            for k in ("G", "L"):
                Z = base[k][r].copy()
                if disc: p = pres[s]; Z[p] = dsc[k][[pos[n] for n in nm[r][p]]]
                o[k] = Z
            return o
        parts = {s: blk(s) for s in idx}; parts["clean"] = blk("test", False)
        order = ["train", "val", "test", "clean"]; b = {k: np.concatenate([parts[s][k] for s in order]) for k in ("G", "L")}
        off = np.cumsum([0] + [len(parts[s]["G"]) for s in order]); rr = {s: np.arange(off[j], off[j + 1]) for j, s in enumerate(order)}
        yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]])
        P_ = fit_arms(arms, b, yy, rr, alpha, "auroc", {"test": rr["test"], "clean": rr["clean"]}, log, f"PAD_E5_{v}")
        lp = lambda s, disc=True: np.stack([Ld[ppos[n]] if disc and p else L0[gi[n]] for n, p in zip(nm[idx[s]], pres[s])]).astype(np.float32)
        P_["probe"] = C.probe(lp("train"), y["train"], {"test": lp("test"), "clean": lp("test", False)})
        e = v8l[v8l.position == v].set_index("image").loc[nm[idx["test"]]]; P_["v8L"] = {"test": np.c_[1 - e.p_reversed, e.p_reversed], "clean": np.c_[1 - e.p_clean, e.p_clean]}
        for a in P_: out[(v, a)] = P_[a]
        for a in arms + ("probe",):
            sc.append(pd.DataFrame({"test": "PAD_E5", "position": v, "arm": a, "image": nm[idx["test"]], "cluster": pt[idx["test"]], "label": y["test"], "present": pres["test"],
                                    "p_reversed": P_[a]["test"][:, 1], "p_clean": P_[a]["clean"][:, 1]}))
    FB = boot.FoldBoot([(y["test"], pt[idx["test"]])])
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for a in arms:
                for c in ("probe", "v8L"):
                    r = FB.contrast([out[(v, a)][w]], [out[(v, c)][w]], alpha=0.05); prim = a == "A" and c == "probe" and v == "inside" and w == "test"
                    rows.append({"test": "E5 PAD location (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": a,
                                 "comparator": "PanDerm probe refitted" if c == "probe" else "v8L", "metric": "auroc", **r["auroc"], "primary": prim,
                                 "verdict": ("beaten" if r["auroc"]["diff"] > 0 and r["auroc"]["p"] < 0.05 else "not beaten") if prim else "reported"})
    # ---------------- E2 BCN (reported)
    from wtss.synthetic import presence_vector as pv
    df = C.load_df(); fo = C.fold_ids(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); base = {"G": V.G("bcn", list(names)), "L": V.L("bcn", list(names))}
    E2 = pd.read_csv(C.ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]; dsc = {}
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(V8.FE8 / f"bcnloc_{v}_new_names.csv").name); dsc[v] = ({"G": V.G(f"bcnloc_{v}", nn), "L": V.L(f"bcnloc_{v}", nn)}, {n: j for j, n in enumerate(nn)})
    pr, folds = {}, []
    for k in range(5):
        sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; y = {s: Yb[i] for s, i in idx.items()}
        pres = {"train": pv(names[idx["train"]], y["train"], 0, "train_corr"), "val": pv(names[idx["val"]], y["val"], 0, "train_corr"), "test": pv(names[idx["test"]], y["test"], 0, "test_rev")}
        folds.append((y["test"], les[idx["test"]]))
        for v in ("outside", "inside"):
            F, pos = dsc[v]
            def blk(s, disc=True):
                o = {}
                for kk in ("G", "L"):
                    Z = base[kk][idx[s]].copy()
                    if disc: p = pres[s]; Z[p] = F[kk][[pos[n] for n in names[idx[s]][p]]]
                    o[kk] = Z
                return o
            parts = {s: blk(s) for s in idx}; parts["clean"] = blk("test", False); order = ["train", "val", "test", "clean"]
            b = {kk: np.concatenate([parts[s][kk] for s in order]) for kk in ("G", "L")}
            off = np.cumsum([0] + [len(parts[s]["G"]) for s in order]); rr = {s: np.arange(off[j], off[j + 1]) for j, s in enumerate(order)}
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]])
            P_ = fit_arms(arms, b, yy, rr, alpha, "auroc", {"test": rr["test"], "clean": rr["clean"]}, log, f"BCN_E2_{sp}_{v}")
            e = E2[(E2.split == sp) & (E2.position == v)]
            for a in ("R0", "R7_df"):
                ea = e[e.arm == a].set_index("image").loc[names[idx["test"]]]; P_[a] = {"test": np.c_[1 - ea.p_reversed, ea.p_reversed], "clean": np.c_[1 - ea.p_clean, ea.p_clean]}
            for a in P_:
                for w in ("test", "clean"): pr.setdefault((v, a, w), []).append(P_[a][w])
            for a in arms:
                sc.append(pd.DataFrame({"test": "BCN_E2", "split": sp, "position": v, "arm": a, "image": names[idx["test"]], "cluster": les[idx["test"]], "label": y["test"],
                                        "present": pres["test"], "p_reversed": P_[a]["test"][:, 1], "p_clean": P_[a]["clean"][:, 1]}))
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for a in arms:
                for c in ("R0", "R7_df"):
                    r = FB.contrast(pr[(v, a, w)], pr[(v, c, w)], alpha=0.05)
                    rows.append({"test": "E2 BCN protocol (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": a, "comparator": c,
                                 "metric": "auroc", **r["auroc"], "primary": False, "verdict": "reported"})
    pd.concat(sc).to_csv(RES / "location_scores.csv.gz", index=False); pd.DataFrame(log).to_csv(RES / "location_choices.csv", index=False)
    R = pd.DataFrame(rows); R.to_csv(RES / "location.csv", index=False); done("location"); print(R[R.primary | (R.arm == "A")].to_string(), flush=True)
