"""A73 Step 1a (descriptive): metadata-matched baselines.  Each paper probe's frozen image feature (DermFM-Zero-Open pooled feature G;
DermLIP ViT-B/16 and PanDerm-B encode_image features from their code) joined with v19 / v23's metadata block M; v13 BlockProbe head
(training-only per-block standardisation + unit norm; block weights 1, as v23).  C chosen on non-test rows by v19 / v23's rule:
PAD = pooled accuracy of the 5-fold patient-grouped development CV over E7 train + val (seed 17); HAM = E7 val accuracy (fit on
train); grid C in {0.3, 1, 3, 10, 30}, ties to the smaller C.  Reported on T2, T3 and the v16 patient-disjoint folds:
v23 - (probe + M) and v19 - (probe + M), paired cluster bootstrap (compare_v16.compare; 10,000 draws, seed 20261215)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v19"), str(REP / "v17"), str(REP / "v16"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v13 as V, v19, compare_v16 as CV, v16 as P16
from probe import BlockProbe
from sklearn.model_selection import StratifiedGroupKFold
RES = ROOT / "results/final"; RES.mkdir(parents=True, exist_ok=True); W = Path("/workspace/data/final")
CS = (0.3, 1.0, 3.0, 10.0, 30.0); TEST = {"HAM": "T2", "PAD": "T3"}
PROBES = ("Open", "DermLIP_ViT", "DermLIP_PanDerm"); DLF = {"DermLIP_ViT": "DermLIP_ViT-B-16", "DermLIP_PanDerm": "DermLIP_PanDerm-B"}


def feat(probe, ds, keys):
    if probe == "Open": return V.gr("ham" if ds == "HAM" else "pad", keys)["G"]
    z = np.load(W / f"{DLF[probe]}_{ds.lower()}.npz"); pos = {k: i for i, k in enumerate(z["keys"])}
    return z["X"][[pos[k] for k in keys]].astype(np.float64)


def fit(B, y, rows, C):
    m = BlockProbe([1.0, 1.0], C, maxiter=500); m.fit([b[rows] for b in B], y[rows]); return m


def choose(ds, B, d, y):
    sp = d.split.to_numpy(); tr = np.flatnonzero(sp == "train"); va = np.flatnonzero(sp == "val"); dev = np.flatnonzero(sp != "test"); sc = {}
    for C in CS:
        if ds == "HAM":
            sc[C] = int((fit(B, y, tr, C).predict_proba([b[va] for b in B]).argmax(1) == y[va]).sum())
        else:
            ok = 0
            for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(dev)), y[dev], d.cluster.astype(str).to_numpy()[dev]):
                ok += int((fit(B, y, dev[i], C).predict_proba([b[dev[j]] for b in B]).argmax(1) == y[dev[j]]).sum())
            sc[C] = ok
    best = max(sc.values()); return min(c for c in CS if sc[c] == best), sc


def main():
    S = {v: pd.read_csv(ROOT / f"results/{v}/scores.csv.gz", low_memory=False) for v in ("v19", "v23")}
    rows, choices, preds = [], {}, []
    for ds in ("HAM", "PAD"):
        d, _, y, idx = V.task_data(TEST[ds]); keys = list(d.image); M = v19.metadata(ds, keys); te = idx["test"]; names = d.image.to_numpy()[te]
        groups = d.cluster.astype(str).to_numpy()
        for probe in PROBES:
            B = [feat(probe, ds, keys), M]; C, sc = choose(ds, B, d, y); choices[f"{ds}|{probe}+M"] = {"C": C, "dev_scores": sc}; print(ds, probe, "C", C, sc, flush=True)
            p = fit(B, y, idx["train"], C).predict_proba([b[te] for b in B])
            preds.append(pd.DataFrame({"protocol": ds, "arm": f"{probe}+M", "image": names, "label": y[te], "fold": 0, **{f"p{c}": p[:, c] for c in range(p.shape[1])}}))
            for v in ("v19", "v23"):
                t = S[v][(S[v].protocol == ds)].set_index("image").loc[names]; assert (t.label.to_numpy() == y[te]).all()
                for r in CV.compare(y[te], groups[te], {"V16": t[[f"p{c}" for c in range(p.shape[1])]].to_numpy(), f"{probe}+M": p}):
                    rows.append(dict(r, protocol=ds, method=v))
            if ds == "PAD":                                  # v16 patient-disjoint folds, C fixed as chosen
                oof = np.full((len(d), 6), np.nan); fold = np.full(len(d), -1)
                for k, (tr, va, tt) in enumerate(P16.patient_folds(y, groups)):
                    oof[tt] = fit(B, y, tr, C).predict_proba([b[tt] for b in B]); fold[tt] = k
                preds.append(pd.DataFrame({"protocol": "PAD_grouped", "arm": f"{probe}+M", "image": d.image, "label": y, "fold": fold, **{f"p{c}": oof[:, c] for c in range(6)}}))
                for v in ("v19", "v23"):
                    t = S[v][(S[v].protocol == "PAD_grouped")].set_index("image").loc[d.image]; assert (t.label.to_numpy() == y).all() and (t.fold.to_numpy() == fold).all()
                    for r in CV.compare(y, groups, {"V16": t[[f"p{c}" for c in range(6)]].to_numpy(), f"{probe}+M": oof}, folds=fold):
                        rows.append(dict(r, protocol="PAD_grouped", method=v))
    J = pd.DataFrame(rows).rename(columns={"v16_acc": "method_acc"}); J.to_csv(RES / "step1a.csv", index=False)
    pd.concat(preds).to_csv(RES / "step1a_scores.csv.gz", index=False); json.dump(choices, open(RES / "step1a_choices.json", "w"), indent=1)
    print(J[["protocol", "method", "comparator", "method_acc", "reference_acc", "fixes", "breaks", "delta", "low", "high", "p"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
