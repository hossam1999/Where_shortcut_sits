"""Round 5 arm (README): v2 + feature TTA / pooling / head options. Shared by dev5.py (validation only) and test5.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(HERE), str(ROOT / "scripts/round8")]
import candidates as CA
from fastlr import FastLR
W = Path("/workspace/data/p26_panderm"); RES = ROOT / "results/replication/panderm"; R5 = RES / "round5"; R5.mkdir(exist_ok=True)
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Y = df.label.to_numpy(); K = 9
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
A_all = fl.reindex(df.isic_id)[["mvig_in_roi", "mvig_any", "inkmark_in_roi"]].fillna(False).astype(int).to_numpy()
F5 = np.load(W / "feats5.npy", mmap_mode="r")  # tta, view, image, comp, dim
POOLS = {"cls": [0], "clsmean": [0, 1], "clsmean4": [2, 3], "all": [0, 1, 2, 3]}
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)
fold_of = np.empty(len(df), int)
for f, (_, tt) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id)): fold_of[tt] = f

def split_idx(name):
    if name == "their": return {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
    k = int(name[2:]); return {"test": np.flatnonzero(fold_of == k), "val": np.flatnonzero(fold_of == (k + 1) % 10),
                               "train": np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % 10))}

def feats(pool, tta):
    c = POOLS[pool]; t = 1 if tta == "d4" else 0
    return np.concatenate([np.asarray(F5[t, v][:, c]).reshape(len(df), -1) for v in (0, 1)], 1).astype(np.float32)

def metrics(y, P):
    Yh = np.eye(K)[y]; pr = P.argmax(1); ps = Yh.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Yh[:, ps], P[:, ps], average="weighted"), "aupr": average_precision_score(Yh[:, ps], P[:, ps], average="weighted")}
score = lambda y, P: float(np.mean([metrics(y, P)[m] for m in ("wf1", "bacc", "auroc")]))

def mlp_fit(Z, y, wd, epochs=200, every=10, seed=0):
    """Yields (epoch, predict_fn) every `every` epochs; class-balanced CE, AdamW lr 1e-3, 512 hidden, dropout 0.5."""
    torch.manual_seed(seed); d = Z["train"].shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Dropout(0.5), torch.nn.Linear(512, K)).cuda()
    Xt = torch.as_tensor(Z["train"], device="cuda"); yt = torch.as_tensor(y["train"], device="cuda")
    cnt = torch.bincount(yt, minlength=K).float(); wcls = len(yt) / (K * cnt.clamp(min=1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd); g = torch.Generator(device="cuda").manual_seed(seed)
    def pred(X):
        net.eval()
        with torch.no_grad(): p = torch.softmax(net(torch.as_tensor(X, device="cuda")), 1).cpu().numpy()
        net.train(); return p
    for ep in range(1, epochs + 1):
        for b in torch.randperm(len(yt), device="cuda", generator=g).split(256):
            loss = torch.nn.functional.cross_entropy(net(Xt[b]), yt[b], weight=wcls); opt.zero_grad(); loss.backward(); opt.step()
        if ep % every == 0: yield ep, pred

def fit_arm(idx, pool, tta, head, X=None):
    """Per-split choices on this split's validation: mask_cmc mode and C (LR) or weight decay + epoch (MLP).
    Returns (val_score, choice, test probabilities, val probabilities)."""
    X = feats(pool, tta) if X is None else X; y = {s: Y[i] for s, i in idx.items()}; At = A_all[idx["train"]]
    used = [j for j in range(3) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    Xs = {s: X[i] for s, i in idx.items()}; best = None
    for cmc in ("off", "pooled", "per_class"):
        if cmc == "off" or not used: Z = Xs
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["train"], y["train"], At[:, j], cmc) for j in used], 1)
            q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in Xs.items()}
        mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}
        if head == "lr":
            for C in CS:
                clf = FastLR(C, wpow=1.0).fit(Z["train"], y["train"]); v = score(y["val"], clf.predict_proba(Z["val"]))
                if best is None or v > best[0]: best = (v, {"cmc": cmc, "C": C}, clf.predict_proba(Z["test"]), clf.predict_proba(Z["val"]))
        else:
            for wd in (1e-4, 1e-2):
                for ep, pred in mlp_fit(Z, y, wd):
                    v = score(y["val"], pred(Z["val"]))
                    if best is None or v > best[0]: best = (v, {"cmc": cmc, "wd": wd, "epoch": ep}, pred(Z["test"]), pred(Z["val"]))
    return best
