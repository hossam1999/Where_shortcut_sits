"""Robustness check (README, registered): 5 lesion-disjoint re-splits of BCN20000 (StratifiedGroupKFold(10, shuffle, seed 0),
groups = lesion_id; re-split k: test = fold k, val = fold k+1, train = rest). Same frozen features (feats.npz). Their probe
refitted with their own code (panderm_model.downstream.eval_features.linear_probe.train_linear_probe: cost = D*C/100, train only);
our arms with the registered heads (fastlr, selection on val BACC). Crossed re-split x image bootstrap of the paper's metrics."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "scripts/round8"), "/workspace/third_party/PanDerm/classification"]
import candidates as CA
from fastlr import FastLR
from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
W = Path("/workspace/data/p26_panderm"); RES = ROOT / "results/replication/panderm/lesion_split"; RES.mkdir(parents=True, exist_ok=True)
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0); K = 9
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Fz = np.load(W / "feats.npz"); Y = df.label.to_numpy()
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
FLAGS = ["mvig_in_roi", "mvig_any", "inkmark_in_roi"]; A_all = fl.reindex(df.isic_id)[FLAGS].fillna(False).astype(int).to_numpy()
VIN = A_all[:, 0].astype(bool)
folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id))
fold_of = np.empty(len(df), int)
for f, (_, te) in enumerate(folds): fold_of[te] = f


def metrics(y, P):
    Yh = np.eye(K)[y]; pr = P.argmax(1); pres = Yh.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Yh[:, pres], P[:, pres], average="weighted"), "aupr": average_precision_score(Yh[:, pres], P[:, pres], average="weighted")}


def select(X, y, A, modes):
    best = None
    for mode in modes:
        if mode is None or A.shape[1] == 0: Z = X
        else:
            Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], A[:, j], mode) for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in X.items()}
        mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: (v - mu) / sd for s, v in Z.items()}
        for C in CS:
            clf = FastLR(C).fit(Z["train"], y["train"]); v = balanced_accuracy_score(y["val"], clf.predict(Z["val"]))
            if best is None or v > best[0]: best = (v, mode or "none", C, clf.predict_proba(Z["test"]))
    return best


out = {}
for k in range(5):
    idx = {"test": np.flatnonzero(fold_of == k), "val": np.flatnonzero(fold_of == (k + 1) % 10)}
    idx["train"] = np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))
    assert not (set(df.lesion_id.iloc[idx["train"]]) & set(df.lesion_id.iloc[idx["test"]]))
    y = {s: Y[i] for s, i in idx.items()}; sub = lambda F: {s: F[i] for s, i in idx.items()}
    At = A_all[idx["train"]]; used = [j for j in range(3) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    clf = train_linear_probe(torch.tensor(Fz["panderm_plain"][idx["train"]]), torch.tensor(y["train"]), None, None, max_iter=1000, verbose=False, seed=0)
    Pt = clf.predict_proba(torch.tensor(Fz["panderm_plain"][idx["test"]])).detach().cpu().numpy()   # their test_linear_probe path
    A = At[:, used]; arms = {"theirs": (None, None, None, Pt),
            "a_panderm_masked_cmc": select(sub(Fz["panderm_masked"]), y, A, ("pooled", "per_class")),
            "b_dino518_masked_cmc": select(sub(Fz["dino_masked"]), y, A, ("pooled", "per_class")),
            "panderm_masked": select(sub(Fz["panderm_masked"]), y, A[:, :0], (None,)),
            "erm_panderm_ourhead": select(sub(Fz["panderm_plain"]), y, A[:, :0], (None,))}
    out[k] = {"idx_test": idx["test"], "y": y["test"], "vin": VIN[idx["test"]], "P": {a: v[3] for a, v in arms.items()}, "flags_used": [FLAGS[j] for j in used]}
    print(k, {a: {m: round(x, 3) for m, x in metrics(y["test"], v[3]).items()} for a, v in arms.items()}, flush=True)
np.save(RES / "resplits.npy", out, allow_pickle=True)
rng = np.random.default_rng(20261205); rows = []
for a in ("a_panderm_masked_cmc", "b_dino518_masked_cmc", "panderm_masked", "erm_panderm_ourhead"):
    pts = {m: np.mean([metrics(o["y"], o["P"][a])[m] - metrics(o["y"], o["P"]["theirs"])[m] for o in out.values()]) for m in ("wf1", "bacc", "auroc", "aupr")}
    D = []
    for _ in range(2000):
        ks = rng.integers(0, 5, 5); dd = []
        for kk in ks:
            o = out[kk]; b = rng.integers(0, len(o["y"]), len(o["y"])); mo, mt = metrics(o["y"][b], o["P"][a][b]), metrics(o["y"][b], o["P"]["theirs"][b])
            dd.append([mo[m] - mt[m] for m in ("wf1", "bacc", "auroc", "aupr")])
        D.append(np.mean(dd, 0))
    D = np.array(D)
    for j, m in enumerate(("wf1", "bacc", "auroc", "aupr")):
        d = D[:, j]; rows.append({"arm": a, "metric": m, "ours": np.mean([metrics(o["y"], o["P"][a])[m] for o in out.values()]),
                                  "theirs": np.mean([metrics(o["y"], o["P"]["theirs"])[m] for o in out.values()]), "diff": pts[m],
                                  "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
R = pd.DataFrame(rows)
for m in ("wf1", "bacc", "auroc", "aupr"):
    s = (R.metric == m) & R.arm.isin(["a_panderm_masked_cmc", "b_dino518_masked_cmc"]); p = R.loc[s, "p"].to_numpy()
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    R.loc[s, "p_holm"] = adj
R.to_csv(RES / "comparison_lesion_split.csv", index=False); pd.set_option("display.width", 200); print(R.round(4).to_string())
