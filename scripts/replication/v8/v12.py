"""v12 — per-task selected multi-encoder linear probe (docs/PREREGISTRATION_V12.md; registered as "v11" in A72 am. 6, renamed v12
in am. 7, run now under am. 8). Every test set is scored once (a marker file refuses re-runs).
  Encoders (frozen): pd PanDerm-L (armv3 pooling), dl DermLIP PanDerm-B (as v8), dlv DermLIP ViT-B/16 (last-4 resblocks through
  ln_post, averaged, [CLS || mean patch], 1536-d); views masked / ring / whole (v8 definitions); D4 averaging, fp16 (v8feats.run).
  Menu (30): encoder sets {pd, dlv, pd+dl, pd+dlv, pd+dl+dlv} x view sets {W, V2, V3} x tau {0, 0.5}.
  Head: standardisation on the training split; fastlr.FastLR (wpow 0), C in armv3.CS; logit adjustment with training priors.
  Per-task selection on the split's validation set: accuracy for T2 / T3, weighted F1 otherwise (T1, T4, T5, location tests); best C
  per option (first maximum in CS order), then across options ties within 0.002 -> fewer encoders, smaller tau, fewer views, menu order.
Commands:
  ext_main / ext_loc  missing features (pd / dl whole on ham, pad, loc tags; dlv masked / ring / whole everywhere) into the v8 feature dir
  freeze  results/v12/frozen.json (menu + code commit); refuses if it exists
  smoke   selector / assembly check on small train / val slices (no test data)
  score   T1-T5 (tests, comparators, bootstrap and code paths as v8conf.score; v12's own Holm family)
  loc     PAD E5 location re-run (primary: inside reversed AUROC vs PanDerm probe refitted) and the BCN E2 protocol (reported)"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "v7l_p1"), str(HERE)]
import v8conf as V8
from v8conf import C, boot, armv4, fastlr, VF, P27, e6, e7, presence_vector, holm, isic

RES = C.ROOT / "results/v12"; RES.mkdir(parents=True, exist_ok=True); MARK = RES / "scored"; MARK.mkdir(exist_ok=True)
ENCS = {"pd": ["pd"], "dlv": ["dlv"], "pd+dl": ["pd", "dl"], "pd+dlv": ["pd", "dlv"], "pd+dl+dlv": ["pd", "dl", "dlv"]}
VIEWS = {"W": ["whole"], "V2": ["masked", "ring"], "V3": ["masked", "ring", "whole"]}
TAUS = (0.0, 0.5)
MENU = [(e, v, t) for e in ENCS for v in VIEWS for t in TAUS]
BLOCKS = [(e, v) for e in ("pd", "dl", "dlv") for v in ("masked", "ring", "whole")]
ACC_TESTS = ("T2", "T3")


def once(name):
    m = MARK / f"{name}.done"
    if m.exists(): print("REFUSED: already scored", name, flush=True); sys.exit(2)
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


# ------------------------------------------------------------------ features
def blocks(tag, names):
    """{(enc, view): float32 array (len(names) x d)}, joined by name through each source's own row order."""
    out = {}
    for e, v in BLOCKS:
        a, order = V8._source(tag, e, v); pos = {n: i for i, n in enumerate(order)}
        assert len(pos) == len(order), f"duplicate names in {tag} {e} {v}"
        miss = [n for n in names if n not in pos]; assert not miss, f"{tag} {e} {v}: {len(miss)} names missing, e.g. {miss[:3]}"
        out[(e, v)] = np.asarray(a[[pos[n] for n in names]], np.float32)
        assert np.isfinite(out[(e, v)]).all(), f"non-finite {tag} {e} {v}"
    return out


def take(B, idx):
    return {k: a[idx] for k, a in B.items()}


def concat(B, e, v):
    return np.concatenate([B[(x, w)] for x in ENCS[e] for w in VIEWS[v]], 1)


# ------------------------------------------------------------------ head + per-task selection
def score_fn(metric):
    return (lambda y, p: float(accuracy_score(y, p))) if metric == "accuracy" else (lambda y, p: float(f1_score(y, p, average="weighted")))


def simplicity(opt):
    e, v, t = opt; return (len(ENCS[e]), t, len(VIEWS[v]), MENU.index(opt))


def fit12(Bs, y, metric):
    """Bs: {set: blocks dict}, y: {set: labels} with 'train' and 'val'. Returns ({set: probs}, choice dict)."""
    f = score_fn(metric); K = int(y["train"].max()) + 1
    lpr = np.log(np.bincount(y["train"], minlength=K) / len(y["train"]))
    def adj(P, tau): return torch.softmax(torch.as_tensor(np.log(np.clip(P, 1e-30, None)) - tau * lpr), 1).numpy()
    res = {}
    for e in ENCS:
        for v in VIEWS:
            Z = {s: concat(B, e, v) for s, B in Bs.items()}; mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6
            Z = {s: ((z - mu) / sd).astype(np.float32) for s, z in Z.items()}
            best = {t: None for t in TAUS}
            for Cc in armv4.armv3.CS:
                clf = fastlr.FastLR(Cc, wpow=0.0).fit(Z["train"], y["train"]); Pv = clf.predict_proba(Z["val"])
                for t in TAUS:
                    s = f(y["val"], adj(Pv, t).argmax(1))
                    if best[t] is None or s > best[t][0]: best[t] = (s, Cc, clf)
            for t in TAUS:
                s, Cc, clf = best[t]; res[(e, v, t)] = (s, Cc, {k: adj(clf.predict_proba(z), t) for k, z in Z.items()})
            del Z
    top = max(r[0] for r in res.values()); tie = [o for o in MENU if res[o][0] >= top - 0.002]
    pick = min(tie, key=simplicity); s, Cc, P = res[pick]
    ch = {"option": "|".join([pick[0], pick[1], f"tau{pick[2]:g}"]), "C": Cc, f"val_{metric}": s, "top_val": top, "n_ties": len(tie),
          "all_val": ";".join(f"{o[0]}|{o[1]}|tau{o[2]:g}={res[o][0]:.4f}" for o in MENU)}
    return P, ch


def run(Bs, y, metric, log, tag):
    P, ch = fit12(Bs, y, metric); log.append({"test": tag, "arm": "v12", "metric_selected_on": metric, **ch})
    print(tag, {k: v for k, v in log[-1].items() if k != "all_val"}, flush=True); return P


# ------------------------------------------------------------------ extraction
def ext_main():
    es = ("pd", "dl", "dlv")
    for e in es:                                                                    # BCN (pd / dl all views exist from v8)
        if e == "dlv": VF.run("bcn", e, ["masked", "ring", "whole"])
    for e in es:                                                                    # HAM (pd masked / ring = e6_v7.npy)
        v = [x for x in ("masked", "ring", "whole") if not (e == "pd" and x in ("masked", "ring"))]
        VF.run("ham", e, v)
    md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
    assert list(pd.read_csv(VF.OUT / "pad_names.csv").name) == list(md.img_id)
    for e in es: VF.run(None, e, ["masked", "ring", "whole"], names=list(md.img_id), loader=P27.load, M=Mp, tag="pad")
    print("V12_EXT_MAIN_DONE", flush=True)


def ext_loc():
    es = ("pd", "dl", "dlv"); md = pd.read_csv(P27.W / "table.csv"); M = np.load(P27.W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
    import location as LOC
    f, tab = V8.bcn_loc_needed(); Mb = dict(np.load(C.W / "masks224.npz"))
    for pos, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
        place = {n: (x, yy) for n, x, yy in zip(f.image, f[cx], f[cy])}; tag = f"bcnloc_{pos}_new"
        assert list(pd.read_csv(VF.OUT / f"{tag}_names.csv").name) == list(f.image)
        for e in es:
            v = [x for x in ("masked", "ring", "whole") if not (e == "pd" and x in ("masked", "ring"))]
            VF.run(None, e, v, names=list(f.image), loader=(lambda n, p=place: LOC.render(n, p[n])), M=Mb, tag=tag)
    need, _ = V8.pad_loc_needed(); place = pd.read_pickle(P27.W / "place.pkl")
    for pos in ("outside", "inside"):
        tag = f"padloc_{pos}"; assert list(pd.read_csv(VF.OUT / f"{tag}_names.csv").name) == list(need.img_id)
        for e in es: VF.run(None, e, ["masked", "ring", "whole"], names=list(need.img_id), loader=(lambda n, p=pos: P27.render(P27.load(n), place[n][p])), M=Mp, tag=tag)
    print("V12_EXT_LOC_DONE", flush=True)


def freeze():
    fz = RES / "frozen.json"; assert not fz.exists(), "already frozen"
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "scripts/replication/v8/v12.py", "scripts/replication/v8/v8feats.py"], cwd=C.ROOT,
                           capture_output=True, text=True).stdout.strip()
    assert not dirty, "commit v12.py / v8feats.py before freezing"
    json.dump({"method": "v12", "config": {"menu": [list(o) for o in MENU], "encoders": ENCS, "views": VIEWS, "taus": list(TAUS),
               "C_grid": list(armv4.armv3.CS), "selection": "per split on its validation set: accuracy (T2, T3), weighted F1 otherwise; best C per "
               "option (first max in CS order); ties within 0.002 -> fewer encoders, smaller tau, fewer views, menu order", "eraser": "none"},
               "code_commit": sha, "frozen_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
               "confirmation_scores_existing_at_freeze": "none for v12"}, open(fz, "w"), indent=1)
    print("FROZEN v12", sha, flush=True)


def smoke():
    """Train / val slices of BCN rs0 only (no test indices touched)."""
    df = C.load_df(); fo = C.fold_ids(df); i = C.split_idx(df, fo, "rs0"); rng = np.random.default_rng(0)
    tr = rng.choice(i["train"], 1500, replace=False); va = rng.choice(i["val"], 500, replace=False)
    names = df.image.to_numpy(); Y = df.label.to_numpy()
    B = blocks("bcn", list(names[np.r_[tr, va]])); n = len(tr)
    Bs = {"train": take(B, np.arange(n)), "val": take(B, np.arange(n, n + len(va)))}
    log = []; P = run(Bs, {"train": Y[tr], "val": Y[va]}, "wf1", log, "smoke_rs0")
    assert np.allclose(P["val"].sum(1), 1, atol=1e-5) and P["val"].shape == (len(va), int(Y.max()) + 1)
    print("SMOKE_OK", {k: (v.shape) for k, v in B.items()}, flush=True)


# ------------------------------------------------------------------ T1-T5
def score():
    once("T1-T5"); log, rows, sc = [], [], []
    # ---- HAM, their split (T1) and re-splits (T4)
    h = pd.read_csv(e6.CSV); Y = h.label.to_numpy(); les = h.lesion_id.to_numpy(); Bh = blocks("ham", list(h.image))
    g6 = json.load(open(C.RES / "e6_gate.json")); rep6 = bool(g6["reproduced_0.05"])
    i = {s: np.flatnonzero((h.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: Y[v] for s, v in i.items()}
    P = run({s: take(Bh, v) for s, v in i.items()}, y, "wf1", log, "T1")
    gp = [p for p in sorted(e6.OUT.rglob("*.csv")) if "probability_class_0" in open(p).readline()]; assert len(gp) == 1, gp
    g = pd.read_csv(gp[0]); g["image"] = g.filename.astype(str).str.split("/").str[-1]; g = g.set_index("image").loc[h.image.to_numpy()[i["test"]]]
    assert (g.true_label.to_numpy() == y["test"]).all(), "PanDerm gate labels differ"
    Pg = g[[f"probability_class_{c}" for c in range(7)]].to_numpy()
    r = boot.FoldBoot([(y["test"], les[i["test"]])]).contrast([P["test"]], [Pg], alpha=0.05)
    rows.append({"test": "T1", "dataset": "HAM10000", "split": "PanDerm HAM_clean", "comparator": "PanDerm-L linear probe (their code)", "arm": "v12",
                 "metric": "wf1", "gate_reproduced": rep6, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
    for arm, PP in (("v12", P["test"]), ("PanDerm_probe_gate", Pg)):
        sc.append(pd.DataFrame({"test": "T1", "arm": arm, "image": h.image.to_numpy()[i["test"]], "cluster": les[i["test"]], "label": y["test"], **{f"p{c}": PP[:, c] for c in range(7)}}))
    Lp = np.load(C.FE / "e6_lp.npy").astype(np.float32); fo = np.empty(len(h), int)
    from sklearn.model_selection import StratifiedGroupKFold
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(h)), Y, les)): fo[te] = f
    pr = {"v12": [], "R0": []}; folds = []
    for k in range(5):
        i = {"test": np.flatnonzero(fo == k), "val": np.flatnonzero(fo == (k + 1) % 10), "train": np.flatnonzero((fo != k) & (fo != (k + 1) % 10))}
        y = {s: Y[v] for s, v in i.items()}; folds.append((y["test"], les[i["test"]]))
        P = run({s: take(Bh, v) for s, v in i.items()}, y, "wf1", log, f"T4_rs{k}")
        P["R0"] = C.probe(Lp[i["train"]], y["train"], {"test": Lp[i["test"]]})["test"]; P["v12"] = P["test"]
        for a in pr:
            pr[a].append(P[a]); sc.append(pd.DataFrame({"test": "T4", "split": f"rs{k}", "arm": a, "image": h.image.to_numpy()[i["test"]], "cluster": les[i["test"]],
                                                         "label": y["test"], **{f"p{c}": P[a][:, c] for c in range(7)}}))
    r = boot.FoldBoot(folds).contrast(pr["v12"], pr["R0"], alpha=0.05)
    rows.append({"test": "T4", "dataset": "HAM10000", "split": "5 lesion-disjoint re-splits (E6)", "comparator": "PanDerm probe refitted (R0)", "arm": "v12",
                 "metric": "wf1", "gate_reproduced": None, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
    del Bh
    # ---- DermLIP splits (T2 HAM, T3 PAD), accuracy, selection on validation accuracy
    G = pd.read_csv(C.RES / "e7_gate.csv"); md = pd.read_csv(P27.W / "table.csv")
    for test, ds in (("T2", "HAM"), ("T3", "PAD")):
        if ds == "HAM":
            d, _ = e7.ham_frame(); Bd = blocks("ham", list(d.image)); clus = d.lesion_id.to_numpy()
        else:
            d = pd.read_csv(e7.DATA["PAD"]); d["image"] = d.image_path.str.split("/").str[-1]; assert set(d.image) <= set(md.img_id)
            Bd = blocks("pad", list(d.image)); clus = d.image.str.split("_").str[1].to_numpy()
        i = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: d.label.to_numpy()[v] for s, v in i.items()}
        P = run({s: take(Bd, v) for s, v in i.items()}, y, "accuracy", log, test)
        names = d.image.to_numpy()[i["test"]]; FB = boot.FoldBoot([(y["test"], clus[i["test"]])]); K = P["test"].shape[1]
        for mo in e7.MODELS:
            Pd = e7.probs_of(pd.read_csv(e7.OUT / f"gate_{ds}_{mo}_pred.csv"), names); rep = bool(G[(G.dataset == ds) & (G.model == mo)]["reproduced_0.05"].iloc[0])
            r = FB.contrast([P["test"]], [Pd], alpha=0.05)["err"]
            rows.append({"test": test, "dataset": ds, "split": "DermFM-Zero LP split", "comparator": f"{mo} linear probe (their code)", "arm": "v12", "metric": "accuracy",
                         "gate_reproduced": rep, "val_a": 1 - r["val_a"], "val_b": 1 - r["val_b"], "diff": -r["diff"], "lo": -r["hi"], "hi": -r["lo"],
                         "lo95": -r["hi95"], "hi95": -r["lo95"], "p": r["p"]})
            sc.append(pd.DataFrame({"test": test, "arm": mo, "image": names, "cluster": clus[i["test"]], "label": y["test"], **{f"p{c}": Pd[:, c] for c in range(K)}}))
        sc.append(pd.DataFrame({"test": test, "arm": "v12", "image": names, "cluster": clus[i["test"]], "label": y["test"], **{f"p{c}": P["test"][:, c] for c in range(K)}}))
        del Bd
    # ---- BCN test folds (T5) vs R0 of E1
    df = C.load_df(); fo = C.fold_ids(df); Bb = blocks("bcn", list(df.image)); Yb = df.label.to_numpy()
    E1 = pd.read_csv(C.ROOT / "results/v7l_p1/e1_scores.csv.gz"); pr = {"v12": [], "R0": []}; folds = []; K = int(Yb.max()) + 1
    for k in range(5):
        i = C.split_idx(df, fo, f"rs{k}"); y = {s: Yb[v] for s, v in i.items()}; folds.append((y["test"], df.lesion_id.to_numpy()[i["test"]]))
        P = run({s: take(Bb, v) for s, v in i.items()}, y, "wf1", log, f"T5_rs{k}")
        e = E1[(E1.arm == "R0") & (E1.split == f"rs{k}")].set_index("image").loc[df.image.to_numpy()[i["test"]]]
        pr["v12"].append(P["test"]); pr["R0"].append(e[[f"p{c}" for c in range(K)]].to_numpy())
        sc.append(pd.DataFrame({"test": "T5", "split": f"rs{k}", "arm": "v12", "image": df.image.to_numpy()[i["test"]], "cluster": df.lesion_id.to_numpy()[i["test"]],
                                "label": y["test"], **{f"p{c}": P["test"][:, c] for c in range(K)}}))
    r = boot.FoldBoot(folds).contrast(pr["v12"], pr["R0"], alpha=0.05)
    rows.append({"test": "T5", "dataset": "BCN20000", "split": "5 lesion-disjoint test folds (E1)", "comparator": "R0 (E1)", "arm": "v12", "metric": "wf1",
                 "gate_reproduced": None, **r["wf1"], "acc_arm": 1 - r["err"]["val_a"], "acc_comp": 1 - r["err"]["val_b"]})
    R = pd.DataFrame(rows); fam = R.test.isin(["T1", "T2", "T3"]) & (R.gate_reproduced == True); R["family"] = fam; R["p_holm"] = np.nan
    if fam.any(): R.loc[fam, "p_holm"] = holm(R.loc[fam, "p"])
    R["verdict"] = np.where(R.test.isin(["T1", "T2", "T3"]), np.where(~R.gate_reproduced.astype(bool), "descriptive (gate not reproduced)",
                            np.where((R["diff"] > 0) & (R.p_holm < 0.05), "beaten", "not beaten")), "reported")
    R.to_csv(RES / "confirmation.csv", index=False); pd.DataFrame(log).to_csv(RES / "confirmation_choices.csv", index=False)
    pd.concat(sc).to_csv(RES / "confirmation_scores.csv.gz", index=False); print(R.to_string(), flush=True); print("V12_SCORE_DONE", flush=True)


# ------------------------------------------------------------------ location tests
def loc():
    once("location"); log, rows, sc = [], [], []
    # ---- PAD, E5 protocol, training-environment validation (primary)
    need, d = V8.pad_loc_needed(); md = pd.read_csv(P27.W / "table.csv"); gi = {n: i for i, n in enumerate(md.img_id)}
    pi = np.load(P27.W / "present_idx.npy"); ppos = {md.img_id[i]: j for j, i in enumerate(pi)}; L0 = np.load(P27.W / "lp.npy").astype(np.float32)
    B0 = blocks("pad", list(md.img_id)); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
    y = {s: d.mal.to_numpy()[i] for s, i in idx.items()}; nm = d.img_id.to_numpy(); pt = d.patient_id.to_numpy()
    pres = {s: (d.present_e5 if s == "val" else d.present).to_numpy()[idx[s]] for s in idx}; out = {}
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(VF.OUT / f"padloc_{v}_names.csv").name); Bd = blocks(f"padloc_{v}", nn); pos = {n: j for j, n in enumerate(nn)}
        Ld = np.load(P27.W / f"loc_lp_{v}.npy").astype(np.float32)
        def feat(s, disc=True):
            Z = take(B0, np.array([gi[n] for n in nm[idx[s]]]))
            if disc:
                p = pres[s]; rows_ = np.array([pos[n] for n in nm[idx[s]][p]], int)
                for k in Z: Z[k] = Z[k].copy(); Z[k][p] = Bd[k][rows_]
            return Z
        def lp(s, disc=True):
            return np.stack([Ld[ppos[n]] if disc and p else L0[gi[n]] for n, p in zip(nm[idx[s]], pres[s])]).astype(np.float32)
        Bs = {s: feat(s) for s in idx}; Bs["clean"] = feat("test", False)
        P = run(Bs, {**y, "clean": y["test"]}, "wf1", log, f"PAD_E5_{v}")
        P["probe"] = C.probe(lp("train"), y["train"], {"test": lp("test"), "clean": lp("test", False)})
        out[(v, "v12")] = P; out[(v, "probe")] = P["probe"]
        for a, PP in (("v12", P), ("probe", P["probe"])):
            sc.append(pd.DataFrame({"test": "PAD_E5", "position": v, "arm": a, "image": nm[idx["test"]], "cluster": pt[idx["test"]], "label": y["test"], "present": pres["test"],
                                    "p_reversed": PP["test"][:, 1], "p_clean": PP["clean"][:, 1]}))
    FB = boot.FoldBoot([(y["test"], pt[idx["test"]])])
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            r = FB.contrast([out[(v, "v12")][w]], [out[(v, "probe")][w]], alpha=0.05)
            for m in ("auroc", "bacc", "wf1"):
                p_ = v == "inside" and w == "test" and m == "auroc"
                rows.append({"test": "PAD-UFES-20 E5 location (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v12",
                             "comparator": "PanDerm probe refitted", "metric": m, **r[m], "primary": p_, "verdict": "reported"})
    del B0
    # ---- BCN, E2 protocol, training-environment validation (reported)
    df = C.load_df(); fo = C.fold_ids(df); Ab, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); B0 = blocks("bcn", list(names))
    E2 = pd.read_csv(C.ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[E2.validation == "train_env"]; Bd = {}
    for v in ("outside", "inside"):
        nn = list(pd.read_csv(VF.OUT / f"bcnloc_{v}_new_names.csv").name); Bd[v] = (blocks(f"bcnloc_{v}", nn), {n: j for j, n in enumerate(nn)})
    pr = {}; folds = []
    for k in range(5):
        sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; y = {s: Yb[i] for s, i in idx.items()}
        pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
        folds.append((y["test"], les[idx["test"]]))
        for v in ("outside", "inside"):
            Fd, pos = Bd[v]
            def feat(s):
                Z = take(B0, idx[s]); p = pres[s]; r_ = np.array([pos[n] for n in names[idx[s]][p]], int)
                for kk in Z: Z[kk] = Z[kk].copy(); Z[kk][p] = Fd[kk][r_]
                return Z
            Bs = {s: feat(s) for s in ("train", "val", "test")}; Bs["clean"] = take(B0, idx["test"])
            P = run(Bs, {**y, "clean": y["test"]}, "wf1", log, f"BCN_E2_{sp}_{v}")
            e = E2[(E2.split == sp) & (E2.position == v)]; PP = {"v12": P}
            for a in ("R0", "R7_df"):
                ea = e[e.arm == a].set_index("image").loc[names[idx["test"]]]; PP[a] = {"test": np.c_[1 - ea.p_reversed, ea.p_reversed], "clean": np.c_[1 - ea.p_clean, ea.p_clean]}
            for a in PP:
                for w in ("test", "clean"): pr.setdefault((v, a, w), []).append(PP[a][w])
            sc.append(pd.DataFrame({"test": "BCN_E2", "split": sp, "position": v, "arm": "v12", "image": names[idx["test"]], "cluster": les[idx["test"]], "label": y["test"],
                                    "present": pres["test"], "p_reversed": P["test"][:, 1], "p_clean": P["clean"][:, 1]}))
    FB = boot.FoldBoot(folds)
    for v in ("inside", "outside"):
        for w in ("test", "clean"):
            for b in ("R0", "R7_df"):
                r = FB.contrast(pr[(v, "v12", w)], pr[(v, b, w)], alpha=0.05)
                for m in ("auroc", "bacc", "wf1"):
                    rows.append({"test": "BCN E2 protocol (train-env validation)", "position": v, "which": "reversed" if w == "test" else "clean", "arm": "v12", "comparator": b,
                                 "metric": m, **r[m], "primary": False, "verdict": "reported"})
    R = pd.DataFrame(rows); pm = R.primary.to_numpy(); R["p_holm"] = np.nan; R.loc[pm, "p_holm"] = holm(R.loc[pm, "p"])
    R.loc[pm, "verdict"] = np.where((R.loc[pm, "diff"] > 0) & (R.loc[pm, "p_holm"] < 0.05), "beaten", "not beaten")
    R.to_csv(RES / "location.csv", index=False); pd.DataFrame(log).to_csv(RES / "location_choices.csv", index=False)
    pd.concat(sc).to_csv(RES / "location_scores.csv.gz", index=False); print(R[R.primary | (R.metric == "auroc")].to_string(), flush=True); print("V12_LOC_DONE", flush=True)


if __name__ == "__main__":
    {"ext_main": ext_main, "ext_loc": ext_loc, "freeze": freeze, "smoke": smoke, "score": score, "loc": loc}[sys.argv[1]]()
