"""v8 / v8L confirmation (docs/PREREGISTRATION_V8.md with Amendment 1). Every test set is scored once (a marker file refuses re-runs).
  v8   the frozen configuration (results/v8/frozen.json): views x encoders, head (LR + logit adjustment tau, or MLP), eraser.
  v8L  v8 with within-class LEACE always on (armv4.leace, shrinkage 0.1, eligible flags by the >= 3 rule; v8L = v8 if v8 already
       uses it). Flags: ISIC 2019 artifact flags (missing = 0) on BCN / HAM; none exist for PAD-UFES-20; location tests: the disc
       flag (+ the ISIC flags on BCN, as E2's R7_df).
  Head choices (C / MLP epochs) on each split's validation set by weighted F1, as in development.
Commands:
  ext    confirmation features for the frozen configuration: HAM10000 (HAM_clean order), PAD-UFES-20 (P27 table order, P27 masks),
         BCN disc renders (E2 placements; images carrying the disc in any role) and PAD disc renders (P27 placements).
  score  T1 HAM their split vs PanDerm's probe (E6 gate run's per-image output), W-F1; T2 HAM / T3 PAD DermLIP splits vs both DermLIP
         probes (E7 gate runs), accuracy; Holm over T1-T3 x {v8, v8L} (reproduced gates only); "beaten" = diff > 0 and Holm p < 0.05
         (95 % intervals beside); T4 HAM re-splits vs PanDerm's probe refitted (R0), T5 BCN test folds vs R0 (E1), reported.
  loc    E2 protocol on the BCN folds (training-environment validation; vs R0 and R7_df of E2; reported) and the E5 PAD-UFES-20
         location re-run (training-environment validation; v8 / v8L vs PanDerm's probe refitted; inside reversed AUROC, patient-level
         bootstrap; Holm over {v8, v8L}; "beaten" = diff > 0 and Holm p < 0.05, 95 % intervals beside)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v7l_p1"), str(HERE)]
import common as C, boot
import armv4, fastlr
import v8dev as D, v8feats as VF
sys.path.insert(0, str(C.ROOT / "scripts/replication/p27_padufes")); import evaluate as P27
import e6, e7
from wtss.synthetic import presence_vector

RES = C.ROOT / "results/v8"; FE8 = VF.OUT; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
FL = pd.read_csv(C.ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")


def frozen():
    return json.load(open(RES / "frozen.json"))["config"]


def views_encs(cfg):
    return D.VIEWSETS[cfg["views"]], D.ENCSETS[cfg["encoders"]]


# ------------------------------------------------------------------ feature access
def _order(tag):
    if (FE8 / f"{tag}_names.csv").exists(): return list(pd.read_csv(FE8 / f"{tag}_names.csv").name)
    if tag == "bcn": return list(C.load_df().image)
    if tag == "ham": return list(pd.read_csv(e6.CSV).image)
    if tag.startswith("bcnloc_"): t = pd.read_csv(C.FE / "disc_table.csv"); return list(t.image[t.feasible])
    raise FileNotFoundError(tag)


def _source(tag, enc, view):
    """(array, names in row order)."""
    pdv = {"bcn": "v7.npy", "ham": "e6_v7.npy", "bcnloc_outside": "disc_outside_v7.npy", "bcnloc_inside": "disc_inside_v7.npy"}
    if enc == "pd" and view in ("masked", "ring") and tag in pdv:
        a = np.load(C.FE / pdv[tag], mmap_mode="r"); return (a[:, :2048] if view == "masked" else a[:, 2048:]), _order(tag)
    t = tag + "_new" if tag.startswith("bcnloc_") else tag
    return np.load(FE8 / f"{t}_{enc}_{view}.npy", mmap_mode="r"), _order(t)


def X(tag, cfg, names):
    vs, es = views_encs(cfg); out = []
    for e in es:
        for v in vs:
            a, order = _source(tag, e, v); pos = {n: i for i, n in enumerate(order)}
            out.append(np.asarray(a[[pos[n] for n in names]], np.float32))
    return np.concatenate(out, 1)


# ------------------------------------------------------------------ heads
def fit8(cfg, Xs, y, A=None, leace=False):
    """Xs, y: {set: ...} with 'train' and 'val'. A: training flags (n_train x j) or None. Returns ({set: probs}, choice)."""
    used = C.eligible(A, y["train"]) if (leace and A is not None and A.shape[1]) else []
    if used:
        f = armv4.leace(Xs["train"], y["train"], np.asarray(A)[:, used]); Xs = {s: f(v) for s, v in Xs.items()}
    mu, sd = Xs["train"].mean(0), Xs["train"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Xs.items()}
    if cfg["head"] == "lr":
        tau = float(cfg["tau"]); K = int(y["train"].max()) + 1; lpr = np.log(np.bincount(y["train"], minlength=K) / len(y["train"]))
        adj = lambda P: torch.softmax(torch.as_tensor(np.log(np.clip(P, 1e-30, None)) - tau * lpr), 1).numpy()
        best = None
        for Cc in armv4.armv3.CS:
            clf = fastlr.FastLR(Cc, wpow=0.0).fit(Z["train"], y["train"]); s = D.wf1(y["val"], adj(clf.predict_proba(Z["val"])).argmax(1))
            if best is None or s > best[0]: best = (s, Cc, clf)
        P = {s: adj(best[2].predict_proba(z)) for s, z in Z.items()}; ch = {"C": best[1], "val_wf1": best[0]}
    else:
        s, ep, net = D.mlp_fit(Z, y)
        with torch.no_grad(): P = {k: torch.softmax(net(torch.as_tensor(z, device="cuda")), 1).cpu().numpy() for k, z in Z.items()}
        ch = {"epochs": ep, "val_wf1": s}
    return P, {**ch, "flags_used": used}


def both(cfg, Xs, y, A, flagnames, log, tag):
    """v8 and v8L. v8 uses LEACE only if the frozen configuration does; v8L always (= v8 if v8 already does)."""
    out = {}
    for arm, le in (("v8", cfg["eraser"] == "leace"), ("v8L", True)):
        if arm == "v8L" and cfg["eraser"] == "leace": out["v8L"] = out["v8"]; log.append({**log[-1], "arm": "v8L", "note": "= v8"}); continue
        P, ch = fit8(cfg, dict(Xs), y, A, le); out[arm] = P
        log.append({"test": tag, "arm": arm, **{k: v for k, v in ch.items() if k != "flags_used"}, "flags_used": ",".join(flagnames[j] for j in ch["flags_used"])})
        print(tag, arm, log[-1], flush=True)
    return out


def isic(image_ids):
    return FL.reindex(image_ids)[C.FLAGS].fillna(False).astype(int).to_numpy()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o])); r = np.empty_like(p); r[o] = adj; return r


def once(name):
    m = MARK / f"{name}.done"
    if m.exists(): print("REFUSED: already scored", name, flush=True); sys.exit(2)
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


# ------------------------------------------------------------------ extraction
def bcn_loc_needed():
    df = C.load_df(); tab = pd.read_csv(C.FE / "disc_table.csv"); f = tab[tab.feasible]; fo = C.fold_ids(df)
    y = df.binary_label.to_numpy().astype(int); gi = f.gi.to_numpy()
    tr = presence_vector(df.image.to_numpy()[gi], y[gi], 0, "train_corr"); te = presence_vector(df.image.to_numpy()[gi], y[gi], 0, "test_rev")
    need = tr | (te & (fo[gi] <= 4)); return f[need], tab


def pad_loc_needed():
    md = pd.read_csv(P27.W / "table.csv"); d = md[md.feasible].copy(); pv = d.present.to_numpy().copy(); m = (d.split == "val").to_numpy()
    pv[m] = presence_vector(d.img_id[m].tolist(), d.mal[m].tolist(), 0, "train_corr"); d["present_e5"] = pv
    need = ((d.split != "val") & d.present) | ((d.split == "val") & d.present_e5); return d[need], d


def ext():
    cfg = frozen(); vs, es = views_encs(cfg); print("frozen", cfg, flush=True)
    for e in es:                                                                        # HAM (pd masked / ring = e6_v7.npy)
        v = [x for x in vs if not (e == "pd" and x in ("masked", "ring"))]
        if v: VF.run("ham", e, v)
    md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
    pd.DataFrame({"name": md.img_id}).to_csv(FE8 / "pad_names.csv", index=False)
    for e in es: VF.run(None, e, vs, names=list(md.img_id), loader=P27.load, M=Mp, tag="pad")
    import location as LOC
    f, tab = bcn_loc_needed(); Mb = dict(np.load(C.W / "masks224.npz"))
    for pos, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
        place = {n: (x, y) for n, x, y in zip(f.image, f[cx], f[cy])}; tag = f"bcnloc_{pos}_new"
        pd.DataFrame({"name": f.image}).to_csv(FE8 / f"{tag}_names.csv", index=False)
        for e in es:
            v = [x for x in vs if not (e == "pd" and x in ("masked", "ring"))]
            if v: VF.run(None, e, v, names=list(f.image), loader=(lambda n, p=place: LOC.render(n, p[n])), M=Mb, tag=tag)
    need, _ = pad_loc_needed(); place = pd.read_pickle(P27.W / "place.pkl")
    for pos in ("outside", "inside"):
        tag = f"padloc_{pos}"; pd.DataFrame({"name": need.img_id}).to_csv(FE8 / f"{tag}_names.csv", index=False)
        for e in es: VF.run(None, e, vs, names=list(need.img_id), loader=(lambda n, p=pos: P27.render(P27.load(n), place[n][p])), M=Mp, tag=tag)
    print("V8_EXT_DONE", flush=True)


# ------------------------------------------------------------------ T1-T5
def score():
    once("T1-T5"); cfg = frozen(); log, rows, sc = [], [], []
    # ---- HAM, their split (T1) and re-splits (T4)
    h = pd.read_csv(e6.CSV); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy(); Xh = X("ham", cfg, list(h.image)); Ah = isic(h.image_id)
    g6 = json.load(open(C.RES / "e6_gate.json")); rep6 = bool(g6["reproduced_0.05"])
    i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: Y[v] for s, v in i.items()}
    P = both(cfg, {s: Xh[v] for s, v in i.items()}, y, Ah[i["train"]], C.FLAGS, log, "T1")
    gp = [p for p in sorted(e6.OUT.rglob("*.csv")) if "probability_class_0" in open(p).readline()]
    assert len(gp) == 1, gp
    g = pd.read_csv(gp[0]); g["image"] = g.filename.astype(str).str.split("/").str[-1]; g = g.set_index("image").loc[h.image.to_numpy()[i["test"]]]
    assert (g.true_label.to_numpy() == y["test"]).all(), "PanDerm gate labels differ"
    Pg = g[[f"probability_class_{c}" for c in range(7)]].to_numpy()
    FB = boot.FoldBoot([(y["test"], les[i["test"]])])
    for arm in ("v8", "v8L"):
        r = FB.contrast([P[arm]["test"]], [Pg], alpha=0.05)
        rows.append({"test": "T1", "dataset": "HAM10000", "split": "PanDerm HAM_clean", "comparator": "PanDerm-L linear probe (their code)", "arm": arm,
                     "metric": "wf1", "gate_reproduced": rep6, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
        sc.append(pd.DataFrame({"test": "T1", "arm": arm, "image": h.image.to_numpy()[i["test"]], "cluster": les[i["test"]], "label": y["test"], **{f"p{c}": P[arm]["test"][:, c] for c in range(7)}}))
    sc.append(pd.DataFrame({"test": "T1", "arm": "PanDerm_probe_gate", "image": h.image.to_numpy()[i["test"]], "cluster": les[i["test"]], "label": y["test"], **{f"p{c}": Pg[:, c] for c in range(7)}}))
    Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); fo = np.empty(len(h), int)
    from sklearn.model_selection import StratifiedGroupKFold
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(h)), Y, les)): fo[te] = f
    pr = {"v8": [], "v8L": [], "R0": []}; folds = []
    for k in range(5):
        i = {"test": np.flatnonzero(fo == k), "val": np.flatnonzero(fo == (k + 1) % 10), "train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10))}
        y = {s: Y[v] for s, v in i.items()}; folds.append((y["test"], les[i["test"]]))
        P = both(cfg, {s: Xh[v] for s, v in i.items()}, y, Ah[i["train"]], C.FLAGS, log, f"T4_rs{k}")
        P["R0"] = C.probe(Lp[i["train"]], y["train"], {"test": Lp[i["test"]]})
        for a in pr: pr[a].append(P[a]["test"]); sc.append(pd.DataFrame({"test": "T4", "split": f"rs{k}", "arm": a, "image": h.image.to_numpy()[i["test"]], "cluster": les[i["test"]], "label": y["test"], **{f"p{c}": P[a]["test"][:, c] for c in range(7)}}))
    FB = boot.FoldBoot(folds)
    for arm in ("v8", "v8L"):
        r = FB.contrast(pr[arm], pr["R0"], alpha=0.05)
        rows.append({"test": "T4", "dataset": "HAM10000", "split": "5 lesion-disjoint re-splits (E6)", "comparator": "PanDerm probe refitted (R0)", "arm": arm,
                     "metric": "wf1", "gate_reproduced": None, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
    # ---- DermLIP splits (T2 HAM, T3 PAD)
    G = pd.read_csv(C.RES / "e7_gate.csv"); md = pd.read_csv(P27.W / "table.csv")
    for test, ds in (("T2", "HAM"), ("T3", "PAD")):
        if ds == "HAM":
            d, _ = e7.ham_frame(); Xd = X("ham", cfg, list(d.image)); clus = d.lesion_id.to_numpy(); A = isic(d.image.str.replace(".jpg", "", regex=False)); fn = C.FLAGS
        else:
            d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; assert set(d.image) <= set(md.img_id)
            Xd = X("pad", cfg, list(d.image)); clus = d.image.str.split("_").str[1].to_numpy(); A = None; fn = []
        i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.label.to_numpy()[v] for s, v in i.items()}
        P = both(cfg, {s: Xd[v] for s, v in i.items()}, y, None if A is None else A[i["train"]], fn, log, test)
        names = d.image.to_numpy()[i["test"]]; FB = boot.FoldBoot([(y["test"], clus[i["test"]])]); K = P["v8"]["test"].shape[1]
        for mo in e7.MODELS:
            Pd = e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), names); rep = bool(G[(G.dataset == ds) & (G.model == mo)]["reproduced_0.05"].iloc[0])
            for arm in ("v8", "v8L"):
                r = FB.contrast([P[arm]["test"]], [Pd], alpha=0.05)["err"]
                rows.append({"test": test, "dataset": ds, "split": "DermFM-Zero LP split", "comparator": f"{mo} linear probe (their code)", "arm": arm, "metric": "accuracy",
                             "gate_reproduced": rep, "val_a": 1 - r["val_a"], "val_b": 1 - r["val_b"], "diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"],
                             "lo95": -r["hi95"], "hi95": -r["lo95"], "p": r["p"]})
            sc.append(pd.DataFrame({"test": test, "arm": mo, "image": names, "cluster": clus[i["test"]], "label": y["test"], **{f"p{c}": Pd[:, c] for c in range(K)}}))
        for arm in ("v8", "v8L"):
            sc.append(pd.DataFrame({"test": test, "arm": arm, "image": names, "cluster": clus[i["test"]], "label": y["test"], **{f"p{c}": P[arm]["test"][:, c] for c in range(K)}}))
    # ---- BCN test folds (T5) vs R0 of E1
    df = C.load_df(); fo = C.fold_ids(df); Xb = X("bcn", cfg, list(df.image)); Ab, _ = C.flags(df); Yb = df.label.to_numpy(); E1 = pd.read_csv(C.ROOT / "results/v7l_p1/e1_scores.csv.gz")
    pr = {"v8": [], "v8L": [], "R0": []}; folds = []; K = int(Yb.max()) + 1
    for k in range(5):
        i = C.split_idx(df, fo, f"rs{k}"); y = {s: Yb[v] for s, v in i.items()}; folds.append((y["test"], df.lesion_id.to_numpy()[i["test"]]))
        P = both(cfg, {s: Xb[v] for s, v in i.items()}, y, Ab[i["train"]], C.FLAGS, log, f"T5_rs{k}")
        e = E1[(E1.arm == "R0") & (E1.split == f"rs{k}")].set_index("image").loc[df.image.to_numpy()[i["test"]]]; P["R0"] = {"test": e[[f"p{c}" for c in range(K)]].to_numpy()}
        for a in pr: pr[a].append(P[a]["test"])
        for a in ("v8", "v8L"): sc.append(pd.DataFrame({"test": "T5", "split": f"rs{k}", "arm": a, "image": df.image.to_numpy()[i["test"]], "cluster": df.lesion_id.to_numpy()[i["test"]], "label": y["test"], **{f"p{c}": P[a]["test"][:, c] for c in range(K)}}))
    FB = boot.FoldBoot(folds)
    for arm in ("v8", "v8L"):
        r = FB.contrast(pr[arm], pr["R0"], alpha=0.05)
        rows.append({"test": "T5", "dataset": "BCN20000", "split": "5 lesion-disjoint test folds (E1)", "comparator": "R0 (E1)", "arm": arm, "metric": "wf1",
                     "gate_reproduced": None, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
    R = pd.DataFrame(rows); fam = R.test.isin(["T1", "T2", "T3"]) & (R.gate_reproduced == True); R["family"] = fam; R["p_holm"] = np.nan
    if fam.any(): R.loc[fam, "p_holm"] = holm(R.loc[fam, "p"])
    R["verdict"] = np.where(R.test.isin(["T1", "T2", "T3"]), np.where(~R.gate_reproduced.astype(bool), "descriptive (gate not reproduced)",
                            np.where((R["diff"] > 0) & (R.p_holm < 0.05), "beaten", "not beaten")), "reported")
    R.to_csv(RES / "confirmation.csv", index=False); pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False)
    pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False); print(R.to_string(), flush=True); print("V8_SCORE_DONE", flush=True)


# ------------------------------------------------------------------ location tests
def loc():
    once("location"); cfg = frozen(); log, rows, sc = [], [], []
    # ---- BCN, E2 protocol, training-environment validation
    df = C.load_df(); fo = C.fold_ids(df); Ab, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); X0 = X("bcn", cfg, list(names))
    E2 = pd.read_csv(C.ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]
    Xd = {}
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(FE8 / f"bcnloc_{v}_new_names.csv").name); Xd[v] = (X(f"bcnloc_{v}", cfg, nn), {n: j for j, n in enumerate(nn)})
    pr = {}; folds = []
    for k in range(5):
        sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; y = {s: Yb[i] for s, i in idx.items()}
        pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
        folds.append((y["test"], les[idx["test"]]))
        for v in ("outside", "inside"):
            Fd, pos = Xd[v]
            def feat(s):
                Z = X0[idx[s]].copy(); p = pres[s]; Z[p] = Fd[[pos[n] for n in names[idx[s]][p]]]; return Z
            Xs = {s: feat(s) for s in ("train", "val", "test")}; Xs["clean"] = X0[idx["test"]]
            A = np.c_[pres["train"].astype(int), Ab[idx["train"]]]
            P = both(cfg, Xs, {**y, "clean": y["test"]}, A, ["disc"] + C.FLAGS, log, f"BCN_E2_{sp}_{v}")
            e = E2[(E2.split == sp) & (E2.position == v)]
            for a in ("R0", "R7_df"):
                ea = e[e.arm == a].set_index("image").loc[names[idx["test"]]]; P[a] = {"test": np.c_[1 - ea.p_reversed, ea.p_reversed], "clean": np.c_[1 - ea.p_clean, ea.p_clean]}
            for a in ("v8", "v8L", "R0", "R7_df"):
                for w in ("test", "clean"): pr.setdefault((v, a, w), []).append(P[a][w])
            for a in ("v8", "v8L"):
                sc.append(pd.DataFrame({"test": "BCN_E2", "split": sp, "position": v, "arm": a, "image": names[idx["test"]], "cluster": les[idx["test"]], "label": y["test"],
                                        "present": pres["test"], "p_reversed": P[a]["test"][:, 1], "p_clean": P[a]["clean"][:, 1]}))
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for a in ("v8", "v8L"):
                for b in ("R0", "R7_df"):
                    r = FB.contrast(pr[(v, a, w)], pr[(v, b, w)], alpha=0.05)
                    for m in ("auroc", "bacc", "wf1"):
                        rows.append({"test": "BCN E2 protocol (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": a, "comparator": b,
                                     "metric": m, **r[m], "primary": False, "verdict": "reported"})
    # ---- PAD, E5 protocol, training-environment validation
    need, d = pad_loc_needed(); md = pd.read_csv(P27.W / "table.csv"); gi = {n: i for i, n in enumerate(md.img_id)}
    pi = np.load(P27.W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}; L0 = np.load(P27.W / "lp.npy").astype(np.float32)
    X0 = X("pad", cfg, list(md.img_id)); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}
    nm = d.img_id.to_numpy(); pres = {s: (d.present_e5 if s == "val" else d.present).to_numpy()[idx[s]] for s in idx}; pt = d.patient_id.to_numpy()
    out = {}
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(FE8 / f"padloc_{v}_names.csv").name); Fd = X(f"padloc_{v}", cfg, nn); pos = {n: j for j, n in enumerate(nn)}
        Ld = np.load(P27.W / f"loc_lp_{v}.npy").astype(np.float32)
        def feat(s, disc=True):
            Z = X0[[gi[n] for n in nm[idx[s]]]].copy()
            if disc: p = pres[s]; Z[p] = Fd[[pos[n] for n in nm[idx[s]][p]]]
            return Z
        def lp(s, disc=True):
            return np.stack([Ld[ppos[n]] if disc and p else L0[gi[n]] for n, p in zip(nm[idx[s]], pres[s])]).astype(np.float32)
        Xs = {s: feat(s) for s in idx}; Xs["clean"] = feat("test", False)
        P = both(cfg, Xs, {**y, "clean": y["test"]}, pres["train"].astype(int)[:, None], ["disc"], log, f"PAD_E5_{v}")
        P["probe"] = C.probe(lp("train"), y["train"], {"test": lp("test"), "clean": lp("test", False)})
        for a in P: out[(v, a)] = P[a]
        for a in ("v8", "v8L", "probe"):
            sc.append(pd.DataFrame({"test": "PAD_E5", "position": v, "arm": a, "image": nm[idx["test"]], "cluster": pt[idx["test"]], "label": y["test"], "present": pres["test"],
                                    "p_reversed": P[a]["test"][:, 1], "p_clean": P[a]["clean"][:, 1]}))
    FB = boot.FoldBoot([(y["test"], pt[idx["test"]])]); prim = []
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for a in ("v8", "v8L"):
                r = FB.contrast([out[(v, a)][w]], [out[(v, "probe")][w]], alpha=0.05)
                for m in ("auroc", "bacc", "wf1"):
                    p_ = v == "inside" and w == "test" and m == "auroc"
                    rows.append({"test": "PAD-UFES-20 E5 location (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": a,
                                 "comparator": "PanDerm probe refitted", "metric": m, **r[m], "primary": p_, "verdict": "reported"})
    R = pd.DataFrame(rows); pm = R.primary.to_numpy(); R["p_holm"] = np.nan; R.loc[pm, "p_holm"] = holm(R.loc[pm, "p"])
    R.loc[pm, "verdict"] = np.where((R.loc[pm, "diff"] > 0) & (R.loc[pm, "p_holm"] < 0.05), "beaten", "not beaten")
    R.to_csv(RES / "location.csv", index=False); pd.DataFrame(log).to_csv(RES / "location_choices.csv", index=False)
    pd.concat(sc).to_csv(RES / "location_scores.csv.gz", index=False); print(R[R.primary | (R.metric == "auroc")].to_string(), flush=True); print("V8_LOC_DONE", flush=True)


if __name__ == "__main__":
    {"ext": ext, "score": score, "loc": loc}[sys.argv[1]]()
