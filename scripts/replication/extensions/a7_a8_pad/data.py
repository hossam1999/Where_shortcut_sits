"""Read-only data adapters for the A73 am. 17 extension.  Rows, blocks, flags and presence exactly as the registered pipelines
(ablate.pad / ablate.bcn / a3.loc_ham with am. 16 / padgroup + d7.pad_star); nothing is written.
Import only from run.py after the CUDA guard (CUDA_VISIBLE_DEVICES='' -> every helper runs on the CPU)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; REP = ROOT / "scripts/replication"; FIN = REP / "final"
for p in (FIN, ROOT / "src", REP / "v19", REP / "v17", REP / "v13", REP / "v11", REP / "v8", REP / "v7l_p1", REP / "arm_v3", HERE):
    if str(p) not in sys.path: sys.path.append(str(p))
RES = ROOT / "results/final"


def cpu_leace():
    """vf.leace_map with the CPU path of v8dev.leace (same map; the original fits used the GPU)."""
    import vf as VFm, v8dev as D
    cache = {}
    def leace_map(X, y, A):                       # memoised per training set (the A7 grid refits the same map 10 times)
        import hashlib
        k = hashlib.sha1(np.ascontiguousarray(X).tobytes() + np.asarray(y).tobytes() + np.ascontiguousarray(A).tobytes()).hexdigest()
        if k not in cache: cache.clear(); cache[k] = D.leace(X, y, A, dev="cpu")
        return cache[k]
    VFm.leace_map = leace_map
    import core, probe                                   # same device for every fit: BlockProbe (incl. ablate.Arm's) on the CPU, float64
    core.assert_cpu(); _init = probe.BlockProbe.__init__
    if not getattr(probe.BlockProbe, "_cpu_forced", False):
        def init(self, *a, **k): k["device"] = "cpu"; _init(self, *a, **k)
        probe.BlockProbe.__init__ = init; probe.BlockProbe._cpu_forced = True
    return VFm


def locked(dataset, arm, position):
    """Recorded alpha / C of an ablation arm (list over splits) from results/final/ablation_rows/<dataset>.csv."""
    f = {"ham": "ham_am16"}.get(dataset, dataset)                     # HAM: the am. 16 corrected rows only (A1 / A3 / A4 / A6)
    R = pd.read_csv(RES / f"ablation_rows/{f}.csv"); r = R[(R.kind == "arm") & (R.arm == arm) & (R.position == position) & (R.test == "reversed")].iloc[0]
    al = [float(x) for x in str(r.alpha).split(";")]; cs = [float(x) for x in str(r.C).split(";")]; return list(zip(al, cs)), float(r.value)


def pad_e5():
    """Per position: dict(B, yy, ix, A, y_test, groups_test, test_ids, train_ids, ...) as ablate.pad (A0 = saved probe predictions)."""
    import vfpd, a3
    Lc = Path("/workspace/data/final/loc"); d = pd.read_csv(Lc / "table_e5.csv"); nm = d.img_id.to_numpy(); st = np.array([Path(n).stem + ".png" for n in nm])
    pres = d.pres.to_numpy().astype(bool); y = d.mal.to_numpy().astype(int); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}
    Bc = vfpd.whole("padloc_clean", list(st)) + [vfpd.lesion("pad", list(nm))]; te = idx["test"]; out = {}
    for v in ("inside", "outside"):
        dn = list(nm[pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = vfpd.whole(f"padloc_{v}", [Path(n).stem + ".png" for n in dn]) + [vfpd.lesion(f"padloc_{v}", dn)]
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        A0 = {w: pd.read_csv(Lc / f"probe_PanDerm_{v}_{w}.csv").set_index("image").loc[st[te]].p1.to_numpy() for w in ("reversed", "clean")}
        out[v] = [dict(B=B, yy=yy, ix=ix, A=A, y_test=y[te], groups_test=d.patient_id.to_numpy()[te], test_ids=nm[te], A0=A0, split="E5", pres_test=pres[te],
                       split_ids={s: nm[i] for s, i in idx.items()})]
    return out, {"table": str(Lc / "table_e5.csv"), "n": len(d), "unit": "patient"}


def bcn_e2():
    """Per position: list over the 5 re-splits, as ablate.bcn (A0 = R0 from e2_scores)."""
    import common as C, a3
    from wtss.synthetic import presence_vector
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Yb = df.binary_label.to_numpy().astype(int); les = df.lesion_id.to_numpy(); names = df.image.to_numpy()
    tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy(); fn = list(tab.image[tab.feasible]); fpos = {n: j for j, n in enumerate(fn)}
    Bc = a3.PDB("bcn", "bcn", list(names)); E2 = pd.read_csv(ROOT / "results/v7l_p1/e2_scores.csv.gz"); E2 = E2[(E2.arm == "R0") & (E2.validation == "train_env")]; out = {}
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"bcnloc_{v}", f"bcnloc_{v}", fn); L = []
        for k in range(5):
            sp = f"rs{k}"; idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, sp).items()}; y = {s: Yb[i] for s, i in idx.items()}
            pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
                    "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
            def bl(s):
                rows = idx[s]; o = [b[rows].copy() for b in Bc]; pr = pres[s]; j = np.array([fpos[n] for n in names[rows][pr]], int)
                for t, b in enumerate(o): b[pr] = Bd[t][j]
                return o
            B, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", [b[idx["test"]] for b in Bc])])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + Aall.shape[1]), int)
            A[ix["train"]] = np.c_[pres["train"].astype(int), Aall[idx["train"]]]
            e = E2[(E2.split == sp) & (E2.position == v)].set_index("image").loc[names[idx["test"]]]; assert (e.label.to_numpy() == y["test"]).all()
            L.append(dict(B=B, yy=yy, ix=ix, A=A, y_test=y["test"], groups_test=les[idx["test"]], test_ids=names[idx["test"]], split=sp,
                          A0={"reversed": e.p_reversed.to_numpy(), "clean": e.p_clean.to_numpy()},
                          train_ids=names[idx["train"]], val_ids=names[idx["val"]], pres=pres, idx=idx, Aall=Aall, Yb=Yb, fpos=fpos, pres_test=np.asarray(pres["test"], bool),
                          split_ids={s: names[i] for s, i in idx.items()}))
        out[v] = L
    return out, {"table": str(C.FE / "disc_table.csv"), "n_feasible": int(feas.sum()), "unit": "lesion within split, equal split means"}


def pad_sixclass(ck=None):
    """Patient folds, class order, vF-img-PD per-fold validation / test probabilities (deterministic refit at the recorded choice,
    asserted equal to the saved test predictions, as d7.pad_star) and the probes' per-fold val / test CSVs."""
    import json, padgroup as PG, vf as VFm, vfpd
    d, y, g, fo, spl, sha = PG.folds(); CLS = PG.pad_classes(d); K = 6; dup = PG.dup32(d)
    assert list(CLS) == ["NEV", "BCC", "ACK", "SEK", "SCC", "MEL"] and np.bincount(y, minlength=6).tolist() == [244, 845, 730, 235, 192, 52]
    S = pd.read_csv(RES / "padgroup_vfimgpd_scores.csv.gz"); ch = json.load(open(RES / "padgroup_vfimgpd.json"))["choices"]
    assert (S.image.to_numpy() == d.image.to_numpy()).all() and (S.label.to_numpy() == y).all()
    Bk = vfpd.blocks("pad", "pad_e7", list(d.image)); W = Path("/workspace/data/final/padgroup")
    PROBES = {"PanDerm-L probe": "panderm", "DermLIP_ViT-B-16 probe": "DermLIP_ViT-B-16", "DermLIP_PanDerm-B probe": "DermLIP_PanDerm-B"}
    folds = []
    for k, (tr, va, te) in enumerate(spl):
        c = ch[k]
        def refit(c=c, tr=tr, va=va, te=te):
            m = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in Bk], y[tr]); return {"test": m.predict_proba([b[te] for b in Bk]), "val": m.predict_proba([b[va] for b in Bk])}, {}
        if ck is None: arr, _ = refit()
        else:                                                    # verified checkpoint per fold: features, split and recorded choice
            import core, run
            meta = {"protocol": run.proto_hash(), "features": core.hash_arrays([b[np.r_[tr, va, te]] for b in Bk]), "split": core.hash_arrays(tr, va, te, y[np.r_[tr, va, te]], g[np.r_[tr, va, te]]),
                    "config": core.hash_arrays(json.loads(json.dumps(c, sort_keys=True, default=str))), "fold_sha": sha}
            arr, _ = ck.run(("pad6", f"fold{k}", "all", "vF-img-PD refit"), meta, refit)
        Pt = arr["test"]; sv = S[[f"vF-img-PD|p{j}" for j in range(K)]].to_numpy()[te]; dev = float(np.abs(Pt - sv).max())
        val = {"vF-img-PD": arr["val"]}; test = {"vF-img-PD": sv}
        for n, f in PROBES.items():
            vt = pd.read_csv(W / f"{f}_fold{k}_valtest.csv").set_index("image")
            val[n] = vt.loc[d.image.to_numpy()[va]][[f"p{j}" for j in range(K)]].to_numpy(); test[n] = S[[f"{n}|p{j}" for j in range(K)]].to_numpy()[te]
            dv = np.abs(vt.loc[d.image.to_numpy()[te]][[f"p{j}" for j in range(K)]].to_numpy() - test[n])   # float32 CSV storage: max 1.7e-6 observed, argmax identical
            assert dv.max() < 1e-5, (n, k, "valtest test part != saved", float(dv.max()))
        folds.append(dict(k=k, tr=tr, va=va, te=te, prior=np.bincount(y[tr], minlength=K) / len(tr), val=val, test=test, refit_max_abs_dev=dev))
    return dict(d=d, y=y, g=g, fo=fo, spl=spl, sha=sha, classes=list(CLS), dup=dup, folds=folds)


def ham_loc():
    """HAM10000 (DermLIP split) location data exactly as ablate.ham(am16=True): am. 16 no-disc lesion block (a3.ham_clean_blocks), disc rows
    from a3_hamloc_<v>, flag = disc presence, lesion-cluster groups (e7_meta); A0 = the saved PanDerm-L probe outputs.  One split ("T2")."""
    import a3, ablate
    from v13 import e7_meta
    H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); nm = list(t.image); y = t.mal.to_numpy().astype(int); pres = t.pres.to_numpy().astype(bool)
    idx = {s: np.flatnonzero((t.split == s).to_numpy()) for s in ("train", "val", "test")}; te = idx["test"]; stems = np.array([Path(n).stem for n in nm])
    Bc = a3.ham_clean_blocks(nm); cl = e7_meta("HAM").set_index("image").loc[nm].cluster.astype(str).to_numpy(); out = {}
    for v in ("inside", "outside"):
        dn = list(t.image[t.pres]); dpos = {n: j for j, n in enumerate(dn)}; Bd = a3.PDB(f"hamloc_{v}", f"a3_hamloc_{v}", dn)
        def bl(rows, disc=True):
            o = [b[rows].copy() for b in Bc]
            if disc:
                pr = pres[rows]; j = np.array([dpos[nm[r]] for r in rows[pr]], int)
                for k, b in enumerate(o): b[pr] = Bd[k][j]
            return o
        B, ix = a3._stack([("train", bl(idx["train"])), ("val", bl(idx["val"])), ("test", bl(idx["test"])), ("clean", bl(idx["test"], False))])
        assert all(np.isfinite(b).all() for b in B), "a row without a disc lacks its am. 16 lesion block"
        yy = np.concatenate([y[idx["train"]], y[idx["val"]], y[idx["test"]], y[idx["test"]]]); A = np.zeros((len(yy), 1), int); A[ix["train"], 0] = pres[idx["train"]]
        A0 = {}
        for w in ("reversed", "clean"):
            q = pd.read_csv(ablate.A0D / f"probe_PanDerm_ham_{v}_{w}.csv"); q["stem"] = q.image.map(lambda s_: Path(s_).stem); A0[w] = q.set_index("stem").loc[stems[te]].p1.to_numpy()
        out[v] = [dict(B=B, yy=yy, ix=ix, A=A, y_test=y[te], groups_test=cl[te], test_ids=stems[te], A0=A0, split="T2", pres_test=pres[te],
                       split_ids={s: stems[i] for s, i in idx.items()})]
    return out, {"table": str(H / "table.csv"), "n": len(t), "unit": "lesion cluster"}


def cbd_loc():
    """CBDebug E3 / P16 location data exactly as ablate.cbd: 5 splits, disc presence + trap-set flags (ARTS > 0.5), training-environment
    validation presence (am. 3), image-level groups; A0 = the saved PanDerm-L probe outputs per split."""
    import a3, ablate
    ARTS, image_id = p16_data().ARTS, p16_data().image_id
    CBD = ablate.CBD; sp = {k: pd.read_csv(CBD / f"split{k}_train.csv") for k in range(1, 6)}
    ids = list(np.load(CBD / "images224.npz")["ids"]); cpos = {n: i for i, n in enumerate(ids)}; Bc = a3.PDB("cbd224", "a3_cbd224", ids)
    did = list(np.load(CBD / "location/disc_images.npz")["ids"]); dpos = {n: i for i, n in enumerate(did)}; PR = ablate._cbd_pres(); out = {}
    for v in ("inside", "outside"):
        Bd = a3.PDB(f"cbdloc_{v}", f"a3_cbdloc_{v}", did); L = []
        for k in range(1, 6):
            ii, y, pp = PR[k]
            def bl(s_, disc=True):
                return [np.stack([(Bd[t][dpos[i]] if (disc and p) else Bc[t][cpos[i]]) for i, p in zip(ii[s_], pp[s_])]) for t in range(len(Bc))]
            tr = sp[k].assign(iid=[image_id(n) for n in sp[k]["image"]]).set_index("iid").loc[ii["train"]]
            B, ix = a3._stack([("train", bl("train")), ("val", bl("val")), ("test", bl("test")), ("clean", bl("test", False))])
            yy = np.concatenate([y["train"], y["val"], y["test"], y["test"]]); A = np.zeros((len(yy), 1 + len(ARTS)), int)
            A[ix["train"]] = np.c_[pp["train"].astype(int), (tr[ARTS].to_numpy() > 0.5).astype(int)]
            A0 = {}
            for w in ("reversed", "clean"):
                q = pd.read_csv(ablate.A0D / f"probe_PanDerm_cbd_{k}_{v}_{w}.csv"); q["iid"] = q.image.map(lambda s_: Path(s_).stem)
                assert len(q) == len(ii["test"]); A0[w] = q.set_index("iid").loc[ii["test"]].p1.to_numpy()
            L.append(dict(B=B, yy=yy, ix=ix, A=A, y_test=y["test"], groups_test=np.asarray(ii["test"]).astype(str), test_ids=np.asarray(ii["test"]).astype(str), A0=A0,
                          split=f"split{k}", pres_test=np.asarray(pp["test"], bool), split_ids={s: np.asarray(ii[s]).astype(str) for s in ii}))
        out[v] = L
    return out, {"table": str(CBD / "location/presence.pkl"), "n_ids": len(ids), "unit": "image within split"}


def p16_data():
    """P16's own data module, loaded by file path under another name: it shares the module name 'data' with this file (ablate.cbd and
    a3.loc_cbdebug do 'from data import ARTS, image_id', which would resolve to this module once it is imported)."""
    if "p16_cbdebug_data" not in sys.modules:
        import importlib.util as u
        sp = u.spec_from_file_location("p16_cbdebug_data", REP / "p16_cbdebug/data.py"); m = u.module_from_spec(sp); sp.loader.exec_module(m); sys.modules["p16_cbdebug_data"] = m
    return sys.modules["p16_cbdebug_data"]


LOC = {"pad": pad_e5, "bcn": bcn_e2, "ham": ham_loc, "cbd": cbd_loc}


def ham_saved_references():
    """HAM A1 / A3 / A4 / A6: the saved am. 16 per-image predictions (no refit); A2 / A5 unavailable (am. 16 restriction).
    Returns {(arm, position, test): DataFrame(image, y, p1)} and the published am. 16 values {(arm, position, test): AUROC}."""
    S = pd.read_csv(RES / "ablation_ham_am16_scores.csv.gz"); R = pd.read_csv(RES / "ablation_rows/ham_am16.csv"); out, pub = {}, {}
    for (arm, v, w), g in S.groupby(["arm", "position", "test"]):
        out[(arm, v, w)] = g[["image", "y", "p1"]].reset_index(drop=True)
        pub[(arm, v, w)] = float(R[(R.kind == "arm") & (R.arm == arm) & (R.position == v) & (R.test == w)].value.iloc[0])
    return out, pub
