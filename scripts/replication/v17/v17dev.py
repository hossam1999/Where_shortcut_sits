"""v17 development on NON-TEST rows only (E7 train + val).  Test rows are dropped right after loading and never used.
    python v17dev.py <candidate> [<candidate> ...]
Metrics: (a) PAD 5-fold patient-grouped CV over train+val (seed 17), pooled out-of-fold accuracy; (b) E7 PAD val (fit on train);
(c) E7 HAM val (fit on train).  Appends rows to /workspace/data/v17/dev_log.csv."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v13 as V
from probe import BlockProbe
from sklearn.model_selection import StratifiedGroupKFold
W = Path("/workspace/data/v17"); LOG = W / "dev_log.csv"
LAYERS = (6, 9, 12, 15, 18, 21, "G")
_cache = {}


def data(ds):
    """Non-test rows only, E7 order.  F: (n, 8 views, 7 blocks, 1024) float32; L: E7 L block; y; split; patient cluster."""
    if ds in _cache: return _cache[ds]
    d = V.e7_meta(ds); keep = (d.split != "test").to_numpy(); d = d[keep].reset_index(drop=True); keys = list(d.image)
    z = np.load(W / f"{'pad' if ds == 'PAD' else 'ham'}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
    F = z["F"][[pos[k] for k in keys]].astype(np.float32)
    Lb = V.V11.L("pad_e7" if ds == "PAD" else "ham", keys)
    try: Pb = V.V11.P("pad" if ds == "PAD" else "ham", keys)
    except FileNotFoundError: Pb = None
    out = dict(d=d, F=F, L=Lb, y=d.label.to_numpy(), split=d.split.to_numpy(), cl=d.cluster.astype(str).to_numpy(), P=Pb, tag="pad" if ds == "PAD" else "ham"); _cache[ds] = out; return out


def li(name): return LAYERS.index(name)


MCOLS = ["smoke", "drink", "background_father", "background_mother", "age", "pesticide", "gender", "skin_cancer_history", "cancer_history",
         "has_piped_water", "has_sewage_system", "fitspatrick", "region", "diameter_1", "diameter_2", "itch", "grew", "hurt", "changed", "bleed", "elevation"]


def meta(D):
    """PAD clinical metadata (no 'diagnostic', no 'biopsed'): one-hot categoricals incl. missing; numeric + missing flag."""
    if "M" not in D and D["tag"] == "ham":                 # HAM10000: age, sex, localization only (no dx, dx_type, dataset)
        import pandas as pd2
        m = pd2.read_csv("/workspace/data/ham_seg/HAM10000_metadata.csv", dtype=str).set_index("image_id").loc[[k.rsplit(".", 1)[0] for k in D["d"].image]]
        v = pd2.to_numeric(m["age"], errors="coerce")
        D["M"] = pd2.concat([pd2.DataFrame({"age": v.fillna(0.0), "age_na": v.isna().astype(float)}),
                             pd2.get_dummies(m["sex"].fillna("NA").str.upper(), prefix="sex").astype(float),
                             pd2.get_dummies(m["localization"].fillna("NA").str.upper(), prefix="loc").astype(float)], axis=1).to_numpy(np.float64)
    if "M" not in D:
        import pandas as pd2
        m = pd2.read_csv("/workspace/data/p27_padufes/metadata.csv", dtype=str).set_index("img_id").loc[list(D["d"].image)]
        parts = []
        for c in MCOLS:
            if c in ("age", "diameter_1", "diameter_2", "fitspatrick"):
                v = pd2.to_numeric(m[c], errors="coerce"); parts.append(pd2.DataFrame({c: v.fillna(0.0), c + "_na": v.isna().astype(float)}))
            else:
                parts.append(pd2.get_dummies(m[c].fillna("NA").str.upper(), prefix=c).astype(float))
        D["M"] = pd2.concat(parts, axis=1).to_numpy(np.float64)
    return D["M"]


def scale(D, sc):
    key = "S" + sc
    if key not in D:
        z = np.load(Path("/workspace/data/v18") / f"{D['tag']}_{sc}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
        D[key] = z["F"][[pos[k] for k in D["d"].image]].astype(np.float32)
    return D[key]


# ---------------- candidates: name -> (blocks builder(F, L, view) , weights, C grid, train-augment, TTA)
def blocks_for(spec, D, rows, view):
    """view: int (one dihedral view) or 'mean' (feature average over 8 views)."""
    F = D["F"][rows]; Fv = F.mean(1) if view == "mean" else F[:, view]
    if spec.get("scales") and view == "mean":              # average the view-mean features over extra input scales (v18 files)
        Fv = np.mean([Fv] + [scale(D, sc)[rows] for sc in spec["scales"]], 0)
    out = [Fv[:, li(l)].astype(np.float64) for l in spec["layers"]]
    if spec.get("L"): out.append(D["L"][rows])
    if spec.get("P"): out.append(D["P"][rows])
    if spec.get("M"): out.append(meta(D)[rows])
    for c in spec.get("pdl", []): out.append(pdl(D)[rows, c].astype(np.float64))
    for sc_, l_ in spec.get("hires", []): out.append(scale(D, sc_)[rows][:, li(l_)].astype(np.float64))
    for r_, b_ in spec.get("les", []): out.append(les(D)[rows, r_, b_].astype(np.float64))   # (region 0 lesion / 1 surroundings, block idx 0..3 = 15,18,21,24n)
    return out


def les(D):
    if "LES" not in D:
        z = np.load(Path("/workspace/data/v21") / f"{D['tag']}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
        D["LES"] = z["F"][[pos[k] for k in D["d"].image]].astype(np.float32)
    return D["LES"]


def pdl(D):
    if "PDL" not in D:
        z = np.load(Path("/workspace/data/v20") / f"{D['tag']}_pdl.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
        D["PDL"] = z["F"][[pos[k] for k in D["d"].image]].astype(np.float32)
    return D["PDL"]


def weights(spec):
    w = [spec.get("lw", 1.0) if l != "G" else 1.0 for l in spec["layers"]]
    if spec.get("L"): w.append(spec.get("alpha", 1.0))
    if spec.get("P"): w.append(spec.get("pw", 1.0))
    if spec.get("M"): w.append(spec.get("mw", 1.0))
    w += [spec.get("pdlw", 1.0)] * len(spec.get("pdl", []))
    w += [spec.get("lesw", 1.0)] * len(spec.get("les", []))
    w += [spec.get("hiw", 1.0)] * len(spec.get("hires", []))
    return w


def fit_predict(spec, D, tr, te, C):
    m = BlockProbe(weights(spec), C, maxiter=500)
    if spec.get("aug"):                                     # train on all 8 views as separate rows
        bl = [np.concatenate(b) for b in zip(*[blocks_for(spec, D, tr, v) for v in range(8)])]; m.fit(bl, np.tile(D["y"][tr], 8))
    else:
        m.fit(blocks_for(spec, D, tr, spec.get("train_view", 0)), D["y"][tr])
    if spec.get("tta") == "prob":
        return np.mean([m.predict_proba(blocks_for(spec, D, te, v)) for v in range(8)], 0)
    vt = "mean" if spec.get("tta") == "feat" else 0; p = m.predict_proba(blocks_for(spec, D, te, vt))
    if spec.get("knn"):                                     # cosine k-NN vote on the probe's normalised block features (training rows only)
        a = m.features(blocks_for(spec, D, tr, spec.get("train_view", 0))); b = m.features(blocks_for(spec, D, te, vt))
        a /= np.linalg.norm(a, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True); S = b @ a.T
        k = spec["knn"]; nn = np.argsort(-S, 1)[:, :k]; w = np.exp(np.take_along_axis(S, nn, 1) / spec.get("tau", 0.07))
        q = np.zeros_like(p); np.add.at(q, (np.repeat(np.arange(len(te)), k), D["y"][tr][nn].ravel()), w.ravel()); q /= q.sum(1, keepdims=True)
        p = (1 - spec["kw"]) * p + spec["kw"] * q
    return p


SPECS = {
    "G": dict(layers=["G"]),
    "GL": dict(layers=["G"], L=True, alpha=1.0),
    "G_ttafeat": dict(layers=["G"], train_view="mean", tta="feat"),
    "G_aug_ttaprob": dict(layers=["G"], aug=True, tta="prob"),
    "GL_ttafeat": dict(layers=["G"], L=True, train_view="mean", tta="feat"),
    "GL_aug_ttaprob": dict(layers=["G"], L=True, aug=True, tta="prob"),
    "ML": dict(layers=[6, 9, 12, 15, 18, 21, "G"]),
    "ML_hi": dict(layers=[15, 18, 21, "G"]),
    "ML_hi_L": dict(layers=[15, 18, 21, "G"], L=True),
    "ML_L": dict(layers=[6, 9, 12, 15, 18, 21, "G"], L=True),
    "ML_hi_ttafeat": dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat"),
    "ML_hi_L_ttafeat": dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat"),
    "ML_L_ttafeat": dict(layers=[6, 9, 12, 15, 18, 21, "G"], L=True, train_view="mean", tta="feat"),
    "ML_hi_L_aug_ttaprob": dict(layers=[15, 18, 21, "G"], L=True, aug=True, tta="prob"),
    "ML_hi_L_ttafeat_lw05": dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", lw=0.5),
    "ML_hi_L_ttafeat_a05": dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5),
    "ML_hi_L_ttafeat_a2": dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=2.0),
    "ML_mid_L_ttafeat": dict(layers=[12, 15, 18, 21, "G"], L=True, train_view="mean", tta="feat"),
    "ML_top_L_ttafeat": dict(layers=[18, 21, "G"], L=True, train_view="mean", tta="feat"),
    "ML_hi_LP_ttafeat": dict(layers=[15, 18, 21, "G"], L=True, P=True, train_view="mean", tta="feat"),
    "ML_hi_LP_ttafeat_a05": dict(layers=[15, 18, 21, "G"], L=True, P=True, train_view="mean", tta="feat", alpha=0.5, pw=0.5),
    "ML_hi_L_aug_ttafeat": dict(layers=[15, 18, 21, "G"], L=True, aug=True, tta="feat"),
}
CVMODE = __import__("os").environ.get("V17_CVMODE", "grouped")
for _k in (10, 20):
    for _w in (0.2, 0.4):
        SPECS[f"V17_knn{_k}_w{_w}"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, knn=_k, kw=_w)
SPECS["V18_s224"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, scales=["224_224"])
SPECS["V18_s224_knn10_w0.4"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, scales=["224_224"], knn=10, kw=0.4)
SPECS["V18_s224_288"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, scales=["224_224", "320_288"])
SPECS["V18_s224_288_knn10_w0.4"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, scales=["224_224", "320_288"], knn=10, kw=0.4)
SPECS["META"] = dict(layers=[], M=True)
SPECS["GL_M"] = dict(layers=["G"], L=True, M=True)
SPECS["V17_M"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, M=True)
SPECS["V17_M2"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, M=True, mw=2.0)
SPECS["V17H"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=1.0)
SPECS["V17H_M"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=1.0, M=True)
SPECS["V17H_knn20_w0.4"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=1.0, knn=20, kw=0.4)
SPECS["V17H_knn20_w0.2"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=1.0, knn=20, kw=0.2)
SPECS["PDL"] = dict(layers=[], pdl=[0, 3])
SPECS["V17_PDL"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, pdl=[0, 3])
SPECS["V17_PDL05"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, pdl=[0, 3], pdlw=0.5)
SPECS["V17_PDLall"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, pdl=[0, 1, 2, 3])
SPECS["V21_les"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, les=[(0, 1), (0, 2), (0, 3)])
SPECS["V21_les_bg"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, les=[(0, 1), (0, 2), (0, 3), (1, 3)])
SPECS["V21_les05"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, les=[(0, 1), (0, 2), (0, 3)], lesw=0.5)
SPECS["V21_lesonly"] = dict(layers=[], les=[(0, 0), (0, 1), (0, 2), (0, 3)])
SPECS["V21_les_noL"] = dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat", les=[(0, 1), (0, 2), (0, 3)])
SPECS["SPEC_all"] = dict(layers=[12, 15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, les=[(0, 1), (0, 2), (0, 3), (1, 3)], pdl=[0, 3], pdlw=0.5)
SPECS["SPEC_v17les"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, les=[(0, 1), (0, 2), (0, 3)])
SPECS["HI448"] = dict(layers=[], hires=[("512_448", 15), ("512_448", 18), ("512_448", 21), ("512_448", "G")])
SPECS["HI448_L"] = dict(layers=[], L=True, alpha=0.5, hires=[("512_448", 15), ("512_448", 18), ("512_448", 21), ("512_448", "G")])
SPECS["V17_HI448"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, hires=[("512_448", 18), ("512_448", 21), ("512_448", "G")])
SPECS["V17_HI448_05"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5, hires=[("512_448", 18), ("512_448", 21), ("512_448", "G")], hiw=0.5)
SPECS["V17noL"] = dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat")
SPECS["V17noL_M"] = dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat", M=True)
SPECS["V17noL_M05"] = dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat", M=True, mw=0.5)
SPECS["V17Hm_noL_M"] = dict(layers=[15, 18, 21, "G"], train_view="mean", tta="feat", M=True)
SPECS["V17"] = dict(layers=[15, 18, 21, "G"], L=True, train_view="mean", tta="feat", alpha=0.5)
CS = tuple(float(c) for c in __import__("os").environ.get("V17_CS", "0.1,1,10").split(","))


def evaluate(name, spec=None, datasets=("PAD",)):
    spec = spec or SPECS[name]; rows = []
    for ds in datasets:
        D = data(ds); y = D["y"]; tr = np.flatnonzero(D["split"] == "train"); va = np.flatnonzero(D["split"] == "val")
        for C in CS:
            t0 = time.time(); r = {"candidate": name, "ds": ds, "C": C, "spec": json.dumps(spec), "cvmode": CVMODE}
            p = fit_predict(spec, D, tr, va, C); r["val_correct"] = int((p.argmax(1) == y[va]).sum()); r["val_n"] = len(va)
            if ds == "PAD":
                oof = np.zeros((len(y), int(y.max()) + 1))
                from sklearn.model_selection import StratifiedKFold
                sp = StratifiedKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y) if CVMODE == "image" else \
                    StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y, D["cl"])
                for i, j in sp:
                    oof[j] = fit_predict(spec, D, i, j, C)
                r["cv_correct"] = int((oof.argmax(1) == y).sum()); r["cv_n"] = len(y)
                r["cv_nll"] = float(-np.log(np.clip(oof[np.arange(len(y)), y], 1e-12, 1)).mean())
                np.save(W / "oof" / f"{name}_C{C}_{CVMODE}.npy", oof)
            r["sec"] = round(time.time() - t0); rows.append(r); print(r, flush=True)
            pd.DataFrame([r]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return rows


if __name__ == "__main__":
    (W / "oof").mkdir(parents=True, exist_ok=True)
    global_ds = None
    ds = ("HAM",) if "--hamonly" in sys.argv else (("PAD", "HAM") if "--ham" in sys.argv else ("PAD",))
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]: evaluate(n, datasets=ds)
