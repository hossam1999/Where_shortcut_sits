"""Arm v4 candidates (development, 2026-12-06): v3 features (armv3.features: [plain || lesion-masked] last-4-block CLS+mean, D4 TTA)
with (i) view = plain||masked or masked only, and (ii) artifact eraser = mask_cmc (v3: off / pooled / per_class on validation) or
within-class LEACE (Belrose et al., NeurIPS 2023: oblique, covariance-aware erasure of all linear information about the artifact
flags given the class; shrinkage covariance). Head = class-balanced logistic regression, C on validation by mean(W-F1, BACC, AUROC)."""
import numpy as np, torch
import armv3
from fastlr import FastLR

VIEWS = {"plain_masked": slice(0, 4096), "masked": slice(2048, 4096)}


def leace(Xtr, y, A, shrink=0.1):
    """Within-class LEACE eraser fitted on training data; returns f(Z) -> erased Z. A: n x j flags (0/1)."""
    X = torch.as_tensor(Xtr, dtype=torch.float64, device="cuda"); A = torch.as_tensor(A, dtype=torch.float64, device="cuda")
    yy = torch.as_tensor(y, device="cuda"); Xr = X.clone(); Ar = A.clone()
    for c in torch.unique(yy):
        m = yy == c; Xr[m] -= X[m].mean(0); Ar[m] -= A[m].mean(0)
    mu = X.mean(0); n, d = Xr.shape
    S = Xr.T @ Xr / n; S = (1 - shrink) * S + shrink * torch.trace(S) / d * torch.eye(d, device="cuda", dtype=torch.float64)
    l, V = torch.linalg.eigh(S); l = l.clamp(min=1e-12)
    Wh = (V * l.rsqrt()) @ V.T; Wi = (V * l.sqrt()) @ V.T
    U, s, _ = torch.linalg.svd(Wh @ (Xr.T @ Ar / n), full_matrices=False); U = U[:, s > 1e-10 * s.max().clamp(min=1e-30)]
    Pm = Wh @ U @ U.T @ Wi
    def f(Z):
        Zt = torch.as_tensor(Z, dtype=torch.float64, device="cuda"); return (Zt - (Zt - mu) @ Pm).float().cpu().numpy()
    return f


def fit(X, y, A=None, view="plain_masked", eraser="cmc"):
    """Returns ({set: probabilities}, choice). eraser: 'cmc' (= v3 head on the chosen view) or 'leace'."""
    X = {s: v[:, VIEWS[view]] for s, v in X.items()}
    if eraser == "cmc": return armv3.fit(X, y, A)
    A = np.zeros((len(y["train"]), 0), int) if A is None else np.asarray(A).astype(int)
    K = int(y["train"].max()) + 1
    used = [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    if used:
        f = leace(X["train"], y["train"], A[:, used]); Z = {s: f(v) for s, v in X.items()}
    else:
        Z = X
    mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}
    best = None
    for C in armv3.CS:
        clf = FastLR(C, wpow=1.0).fit(Z["train"], y["train"]); v = armv3._score(y["val"], clf.predict_proba(Z["val"]))
        if best is None or v > best[0]:
            best = (v, {"eraser": "leace" if used else "none", "C": C, "flags_used": used, "val_score": v}, {s: clf.predict_proba(z) for s, z in Z.items()})
    return best[2], best[1]
