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
    R = pd.read_csv(RES / f"ablation_rows/{dataset}.csv"); r = R[(R.kind == "arm") & (R.arm == arm) & (R.position == position) & (R.test == "reversed")].iloc[0]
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
        out[v] = [dict(B=B, yy=yy, ix=ix, A=A, y_test=y[te], groups_test=d.patient_id.to_numpy()[te], test_ids=nm[te], A0=A0, split="E5")]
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
                          train_ids=names[idx["train"]], val_ids=names[idx["val"]], pres=pres, idx=idx, Aall=Aall, Yb=Yb, fpos=fpos))
        out[v] = L
    return out, {"table": str(C.FE / "disc_table.csv"), "n_feasible": int(feas.sum()), "unit": "lesion within split, equal split means"}


def pad_sixclass():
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
        c = ch[k]; m = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in Bk], y[tr]); Pt = m.predict_proba([b[te] for b in Bk])
        sv = S[[f"vF-img-PD|p{j}" for j in range(K)]].to_numpy()[te]; dev = float(np.abs(Pt - sv).max())
        val = {"vF-img-PD": m.predict_proba([b[va] for b in Bk])}; test = {"vF-img-PD": sv}
        for n, f in PROBES.items():
            vt = pd.read_csv(W / f"{f}_fold{k}_valtest.csv").set_index("image")
            val[n] = vt.loc[d.image.to_numpy()[va]][[f"p{j}" for j in range(K)]].to_numpy(); test[n] = S[[f"{n}|p{j}" for j in range(K)]].to_numpy()[te]
            assert np.abs(vt.loc[d.image.to_numpy()[te]][[f"p{j}" for j in range(K)]].to_numpy() - test[n]).max() < 1e-6, (n, k, "valtest test part != saved")
        folds.append(dict(k=k, tr=tr, va=va, te=te, prior=np.bincount(y[tr], minlength=K) / len(tr), val=val, test=test, refit_max_abs_dev=dev))
    return dict(d=d, y=y, g=g, fo=fo, spl=spl, sha=sha, classes=list(CLS), dup=dup, folds=folds)
