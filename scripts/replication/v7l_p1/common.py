"""Shared pieces of the P1 runner (PREREGISTRATION_V7L_P1.md): data, splits, flags, arms R0-R7.
Splits are exactly p26_panderm/lesion_split.py; arm heads are the frozen arm_v3 modules (armv3 / armv7 / armv7l) plus the new
global-LEACE eraser (eraser.py) for R6. PanDerm's probe (R0) is their train_linear_probe with their fixed settings, train only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
PD = "/workspace/third_party/PanDerm/classification"
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3"), str(ROOT / "scripts/round8"),
                str(ROOT / "scripts/replication/p26_panderm")]
import cpufit; cpufit.install()
W = Path("/workspace/data/p26_panderm"); IMG = W / "bcn/BCN20000/images"; FE = Path("/workspace/data/v7l_p1"); FE.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/v7l_p1"; RES.mkdir(parents=True, exist_ok=True)
FLAGS = ["mvig_in_roi", "mvig_any", "inkmark_in_roi"]; K = 9
ARMS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7"]


def load_df():
    return pd.read_csv(W / "bcn/BCN20000/bcn20000.csv")


def flags(df):
    """ISIC 2019 artifact flags (missing = 0, as P26) and a 'missing' indicator for E4."""
    fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
    R = fl.reindex(df.isic_id)[FLAGS]
    return R.fillna(False).astype(int).to_numpy(), R.isna().any(axis=1).to_numpy()


def fold_ids(df):
    """lesion_split.py: StratifiedGroupKFold(10, shuffle=True, random_state=0), groups = lesion_id."""
    fold_of = np.empty(len(df), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), df.label.to_numpy(), df.lesion_id)):
        fold_of[te] = f
    return fold_of


def split_idx(df, fold_of, name):
    """'released' = their split; 'rs<k>' = re-split k: test = fold k, val = fold k+1, train = the rest."""
    if name == "released": return {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
    k = int(name[2:])
    return {"test": np.flatnonzero(fold_of == k), "val": np.flatnonzero(fold_of == (k + 1) % 10),
            "train": np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))}


def eligible(A, y):
    """armv4.fit's rule: a flag is used only if every class has >= 3 training images with it and >= 3 without."""
    A = np.asarray(A).astype(int); K_ = int(y.max()) + 1
    return [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y == c)).sum() >= 3 for v in (0, 1) for c in range(K_))]


def probe(Xtr, ytr, Xs):
    """R0: PanDerm's train_linear_probe (cost = D * C / 100, their seed argument as P26 = 0), training data only."""
    sys.path.insert(0, PD)
    from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
    clf = train_linear_probe(torch.tensor(np.asarray(Xtr, np.float32)), torch.tensor(np.asarray(ytr)), None, None, max_iter=1000, verbose=False, seed=0)
    return {s: clf.predict_proba(torch.tensor(np.asarray(v, np.float32))).detach().cpu().numpy() for s, v in Xs.items()}


def fit_arm(arm, Xlp, Xv7, y, A):
    """Xlp / Xv7: {set: features} (LP feature / v7 [masked || ring_zoom] 4096-d); y: {set: labels} incl. 'train', 'val';
    A: training flags (n_train x j) or None. Returns ({set: probs}, choice dict with C, eraser mode and flags used)."""
    import armv3, armv7, armv7l, eraser
    if arm == "R0":
        return probe(Xlp["train"], y["train"], Xlp), {"C": "their fixed (D*C/100)", "mode": "-", "flags_used": []}
    if arm == "R1": P, ch = armv3.fit(Xlp, y, None)
    elif arm == "R2": P, ch = armv3.fit({s: v[:, :2048] for s, v in Xv7.items()}, y, None)
    elif arm == "R3": P, ch = armv3.fit({s: v[:, 2048:] for s, v in Xv7.items()}, y, None)
    elif arm == "R4": P, ch = armv3.fit(Xv7, y, None)
    elif arm == "R5": P, ch = armv7.fit(Xv7, y, A)
    elif arm == "R6": P, ch = eraser.fit(Xv7, y, A)
    elif arm == "R7": P, ch = armv7l.fit(Xv7, y, A)
    else: raise ValueError(arm)
    mode = ch.get("cmc", ch.get("eraser"))
    return P, {"C": ch["C"], "mode": mode, "flags_used": list(ch.get("flags_used", [])), "val_score": ch.get("val_score")}
