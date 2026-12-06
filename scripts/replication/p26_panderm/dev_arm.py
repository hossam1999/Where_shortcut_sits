"""Arm development on VALIDATION data only (author's request 2026-12-05; see README 'Round 3'). Design space: view in {plain,
plain+masked}, mask_cmc in {off, pooled, per_class}, class weighting power in {0, 0.5, 1}, C in grid. Score = mean(W-F1, BACC,
weighted AUROC) on validation, averaged over 6 validation sets (their split's val + val folds of the 5 lesion-disjoint re-splits).
Test sets are never touched here."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "scripts/round8")]
import candidates as CA
from fastlr import FastLR
W = Path("/workspace/data/p26_panderm"); RES = ROOT / "results/replication/panderm/round3"; RES.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Fz = np.load(W / "feats.npz"); Y = df.label.to_numpy(); K = 9
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
A_all = fl.reindex(df.isic_id)[["mvig_in_roi", "mvig_any", "inkmark_in_roi"]].fillna(False).astype(int).to_numpy()
VIEWS = {"plain": Fz["panderm_plain"], "plain+masked": np.concatenate([Fz["panderm_plain"], Fz["panderm_masked"]], 1)}
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)
splits = [{s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val")}]
fold_of = np.empty(len(df), int)
for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id)): fold_of[te] = f
for k in range(5):
    splits.append({"val": np.flatnonzero(fold_of == (k + 1) % 10), "train": np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))})
def score(y, P):
    Yh = np.eye(K)[y]; ps = Yh.sum(0) > 0; pr = P.argmax(1)
    return np.mean([f1_score(y, pr, average="weighted"), balanced_accuracy_score(y, pr), roc_auc_score(Yh[:, ps], P[:, ps], average="weighted")])
rows = []
for si, idx in enumerate(splits):
    y = {s: Y[i] for s, i in idx.items()}; At = A_all[idx["train"]]
    used = [j for j in range(3) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    for vname, F in VIEWS.items():
        X = {s: F[i] for s, i in idx.items()}
        for cmc in ("off", "pooled", "per_class"):
            if cmc == "off": Z = X
            else:
                Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], At[:, j], cmc) for j in used], 1)
                q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in X.items()}
            mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: (v - mu) / sd for s, v in Z.items()}
            for wp, C in itertools.product((0.0, 0.5, 1.0), CS):
                Pv = FastLR(C, wpow=wp).fit(Z["train"], y["train"]).predict_proba(Z["val"])
                rows.append({"split": si, "view": vname, "cmc": cmc, "wpow": wp, "C": C, "val_score": score(y["val"], Pv)})
    print("split", si, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(RES / "dev_val_grid.csv", index=False)
G = R.groupby(["view", "cmc", "wpow", "C"]).val_score.mean().sort_values(ascending=False)
print(G.head(12).round(4).to_string())
best = G.index[0]; json.dump({"view": best[0], "cmc": best[1], "wpow": best[2], "C": best[3], "val_score": float(G.iloc[0])}, open(RES / "frozen_arm.json", "w"), indent=1)
print("FROZEN", best)
