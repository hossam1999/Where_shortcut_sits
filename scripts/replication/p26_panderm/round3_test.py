"""Arm v2 (frozen recipe, README round 3) scored once on PanDerm's test: their split and the 5 lesion-disjoint re-splits."""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "scripts/round8")]
import candidates as CA
from fastlr import FastLR
W = Path("/workspace/data/p26_panderm"); RES = ROOT / "results/replication/panderm"; R3 = RES / "round3"
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Fz = np.load(W / "feats.npz"); Y = df.label.to_numpy(); K = 9; MET = ("wf1", "bacc", "auroc", "aupr")
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
A_all = fl.reindex(df.isic_id)[["mvig_in_roi", "mvig_any", "inkmark_in_roi"]].fillna(False).astype(int).to_numpy()
F = np.concatenate([Fz["panderm_plain"], Fz["panderm_masked"]], 1); CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)
def metrics(y, P):
    Yh = np.eye(K)[y]; pr = P.argmax(1); ps = Yh.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Yh[:, ps], P[:, ps], average="weighted"), "aupr": average_precision_score(Yh[:, ps], P[:, ps], average="weighted")}
score = lambda y, P: np.mean([metrics(y, P)[m] for m in ("wf1", "bacc", "auroc")])
def v2(idx):
    y = {s: Y[i] for s, i in idx.items()}; At = A_all[idx["train"]]
    used = [j for j in range(3) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    X = {s: F[i] for s, i in idx.items()}; best = None
    for cmc in ("off", "pooled", "per_class"):
        if cmc == "off": Z = X
        else:
            Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], At[:, j], cmc) for j in used], 1)
            q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in X.items()}
        mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: (v - mu) / sd for s, v in Z.items()}
        for C in CS:
            clf = FastLR(C, wpow=1.0).fit(Z["train"], y["train"]); v = score(y["val"], clf.predict_proba(Z["val"]))
            if best is None or v > best[0]: best = (v, cmc, C, clf.predict_proba(Z["test"]))
    return best
rng = np.random.default_rng(20261206); rows = []
# their split
idx = {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
v, cmc, C, Po = v2(idx); np.save(R3 / "probs_v2_theirsplit.npy", Po); print("theirsplit", cmc, C, round(v, 4), flush=True)
te = pd.read_csv(RES / "test_index.csv"); assert (te.label.to_numpy() == Y[idx["test"]]).all()
th = pd.read_csv(RES / "lp/bcn20000.csv").set_index("filename").loc[te.image]; Pt = th[[f"probability_class_{k}" for k in range(K)]].to_numpy(); y = te.label.to_numpy()
mo, mt = metrics(y, Po), metrics(y, Pt); D = []
for _ in range(10000):
    b = rng.integers(0, len(y), len(y)); a, t = metrics(y[b], Po[b]), metrics(y[b], Pt[b]); D.append([a[m] - t[m] for m in MET])
D = np.array(D)
for j, m in enumerate(MET):
    d = D[:, j]; rows.append({"setting": "their_split", "metric": m, "ours": mo[m], "theirs": mt[m], "diff": mo[m] - mt[m], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
print(pd.DataFrame(rows).round(4).to_string(), flush=True)
# lesion-disjoint
out = np.load(RES / "lesion_split/resplits.npy", allow_pickle=True).item()
fold_of = np.empty(len(df), int)
for f, (_, tt) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id)): fold_of[tt] = f
P2 = {}
for k in range(5):
    idx = {"test": np.flatnonzero(fold_of == k), "val": np.flatnonzero(fold_of == (k + 1) % 10)}; idx["train"] = np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))
    assert (np.asarray(out[k]["idx_test"]) == idx["test"]).all()
    v, cmc, C, P2[k] = v2(idx); np.save(R3 / f"probs_v2_resplit{k}.npy", P2[k]); print("resplit", k, cmc, C, round(v, 4), flush=True)
D = []
for _ in range(2000):
    dd = []
    for kk in rng.integers(0, 5, 5):
        o = out[kk]; b = rng.integers(0, len(o["y"]), len(o["y"])); a, t = metrics(o["y"][b], P2[kk][b]), metrics(o["y"][b], o["P"]["theirs"][b]); dd.append([a[m] - t[m] for m in MET])
    D.append(np.mean(dd, 0))
D = np.array(D)
for j, m in enumerate(MET):
    d = D[:, j]; rows.append({"setting": "lesion_disjoint", "metric": m, "ours": np.mean([metrics(out[k]["y"], P2[k])[m] for k in range(5)]),
                              "theirs": np.mean([metrics(out[k]["y"], out[k]["P"]["theirs"])[m] for k in range(5)]),
                              "diff": np.mean([metrics(out[k]["y"], P2[k])[m] - metrics(out[k]["y"], out[k]["P"]["theirs"])[m] for k in range(5)]),
                              "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
R = pd.DataFrame(rows); R.to_csv(R3 / "comparison_v2.csv", index=False); print(R.round(4).to_string())
