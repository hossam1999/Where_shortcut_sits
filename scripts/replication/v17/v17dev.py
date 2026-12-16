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
    out = dict(d=d, F=F, L=Lb, y=d.label.to_numpy(), split=d.split.to_numpy(), cl=d.cluster.astype(str).to_numpy(), P=Pb); _cache[ds] = out; return out


def li(name): return LAYERS.index(name)


# ---------------- candidates: name -> (blocks builder(F, L, view) , weights, C grid, train-augment, TTA)
def blocks_for(spec, D, rows, view):
    """view: int (one dihedral view) or 'mean' (feature average over 8 views)."""
    F = D["F"][rows]; Fv = F.mean(1) if view == "mean" else F[:, view]; out = [Fv[:, li(l)].astype(np.float64) for l in spec["layers"]]
    if spec.get("L"): out.append(D["L"][rows])
    if spec.get("P"): out.append(D["P"][rows])
    return out


def weights(spec):
    w = [spec.get("lw", 1.0) if l != "G" else 1.0 for l in spec["layers"]]
    if spec.get("L"): w.append(spec.get("alpha", 1.0))
    if spec.get("P"): w.append(spec.get("pw", 1.0))
    return w


def fit_predict(spec, D, tr, te, C):
    m = BlockProbe(weights(spec), C, maxiter=500)
    if spec.get("aug"):                                     # train on all 8 views as separate rows
        bl = [np.concatenate(b) for b in zip(*[blocks_for(spec, D, tr, v) for v in range(8)])]; m.fit(bl, np.tile(D["y"][tr], 8))
    else:
        m.fit(blocks_for(spec, D, tr, spec.get("train_view", 0)), D["y"][tr])
    if spec.get("tta") == "prob":
        return np.mean([m.predict_proba(blocks_for(spec, D, te, v)) for v in range(8)], 0)
    return m.predict_proba(blocks_for(spec, D, te, "mean" if spec.get("tta") == "feat" else 0))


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
CS = tuple(float(c) for c in __import__("os").environ.get("V17_CS", "0.1,1,10").split(","))


def evaluate(name, spec=None, datasets=("PAD",)):
    spec = spec or SPECS[name]; rows = []
    for ds in datasets:
        D = data(ds); y = D["y"]; tr = np.flatnonzero(D["split"] == "train"); va = np.flatnonzero(D["split"] == "val")
        for C in CS:
            t0 = time.time(); r = {"candidate": name, "ds": ds, "C": C, "spec": json.dumps(spec)}
            p = fit_predict(spec, D, tr, va, C); r["val_correct"] = int((p.argmax(1) == y[va]).sum()); r["val_n"] = len(va)
            if ds == "PAD":
                oof = np.zeros((len(y), int(y.max()) + 1))
                for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y, D["cl"]):
                    oof[j] = fit_predict(spec, D, i, j, C)
                r["cv_correct"] = int((oof.argmax(1) == y).sum()); r["cv_n"] = len(y)
                r["cv_nll"] = float(-np.log(np.clip(oof[np.arange(len(y)), y], 1e-12, 1)).mean())
                np.save(W / "oof" / f"{name}_C{C}.npy", oof)
            r["sec"] = round(time.time() - t0); rows.append(r); print(r, flush=True)
            pd.DataFrame([r]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return rows


if __name__ == "__main__":
    (W / "oof").mkdir(parents=True, exist_ok=True)
    ds = ("HAM",) if "--hamonly" in sys.argv else (("PAD", "HAM") if "--ham" in sys.argv else ("PAD",))
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]: evaluate(n, datasets=ds)
