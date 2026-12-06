"""Round-2 arms (README, disclosed post-hoc design): their exact probe + mask_cmc on original (a2) or [original || masked] (a3)
PanDerm features. Their split and the 5 lesion-disjoint re-splits."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "scripts/round8"), "/workspace/third_party/PanDerm/classification"]
import candidates as CA
from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
W = Path("/workspace/data/p26_panderm"); RES = ROOT / "results/replication/panderm/round2"; RES.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Fz = np.load(W / "feats.npz"); Y = df.label.to_numpy(); K = 9
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
A_all = fl.reindex(df.isic_id)[["mvig_in_roi", "mvig_any", "inkmark_in_roi"]].fillna(False).astype(int).to_numpy()
FEATS = {"a2": Fz["panderm_plain"], "a3": np.concatenate([Fz["panderm_plain"], Fz["panderm_masked"]], 1)}


def probe(Xtr, ytr, Xte):
    clf = train_linear_probe(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr), None, None, max_iter=1000, verbose=False, seed=0)
    return clf.predict_proba(torch.tensor(Xte, dtype=torch.float32)).detach().cpu().numpy()


def run(idx, tag):
    y = {s: Y[i] for s, i in idx.items()}; At = A_all[idx["train"]]
    used = [j for j in range(3) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    out = {}
    for arm, F in FEATS.items():
        X = {s: F[i] for s, i in idx.items()}; best = None
        for mode in ("pooled", "per_class"):
            Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], At[:, j], mode) for j in used], 1)
            q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())])
            Z = {s: P(v) for s, v in X.items()}
            pv = probe(Z["train"], y["train"], Z["val"]); v = f1_score(y["val"], pv.argmax(1), average="weighted")
            if best is None or v > best[0]: best = (v, mode, Z)
        v, mode, Z = best
        out[arm] = probe(Z["train"], y["train"], Z["test"]); print(tag, arm, mode, round(v, 4), flush=True)
    return out


if __name__ == "__main__":
    idx = {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
    o = run(idx, "theirsplit"); [np.save(RES / f"probs_{a}_theirsplit.npy", p) for a, p in o.items()]
    fold_of = np.empty(len(df), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id)): fold_of[te] = f
    for k in range(5):
        idx = {"test": np.flatnonzero(fold_of == k), "val": np.flatnonzero(fold_of == (k + 1) % 10)}
        idx["train"] = np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))
        o = run(idx, f"resplit{k}"); [np.save(RES / f"probs_{a}_resplit{k}.npy", p) for a, p in o.items()]
    print("ROUND2_DONE", flush=True)
