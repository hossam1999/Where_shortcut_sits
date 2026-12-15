"""Arm R6 (PREREGISTRATION_V7L_P1.md): global LEACE = armv4.leace without the per-class centring, same shrinkage 0.1.
Everything else (flag eligibility, standardisation, head, C grid, selection score) is armv4.fit with eraser='leace', copied
line for line so that R6 and R7 differ only in the centring."""
import os
import numpy as np, torch
import armv3
from fastlr import FastLR


def global_leace(Xtr, A, shrink=0.1):
    """LEACE eraser fitted on training data with global (not within-class) centring; returns f(Z) -> erased Z."""
    dev = os.environ.get("FIT_DEVICE", "cuda")
    X = torch.as_tensor(Xtr, dtype=torch.float64, device=dev); A = torch.as_tensor(A, dtype=torch.float64, device=dev)
    mu = X.mean(0); Xr = X - mu; Ar = A - A.mean(0); n, d = Xr.shape
    S = Xr.T @ Xr / n; S = (1 - shrink) * S + shrink * torch.trace(S) / d * torch.eye(d, device=dev, dtype=torch.float64)
    l, V = torch.linalg.eigh(S); l = l.clamp(min=1e-12)
    Wh = (V * l.rsqrt()) @ V.T; Wi = (V * l.sqrt()) @ V.T
    U, s, _ = torch.linalg.svd(Wh @ (Xr.T @ Ar / n), full_matrices=False); U = U[:, s > 1e-10 * s.max().clamp(min=1e-30)]
    Pm = Wh @ U @ U.T @ Wi
    def f(Z):
        Zt = torch.as_tensor(Z, dtype=torch.float64, device=dev); return (Zt - (Zt - mu) @ Pm).float().cpu().numpy()
    return f


def fit(X, y, A=None):
    """R6 head: identical to armv4.fit(..., eraser='leace') except the eraser is global_leace. Returns ({set: probs}, choice)."""
    A = np.zeros((len(y["train"]), 0), int) if A is None else np.asarray(A).astype(int)
    K = int(y["train"].max()) + 1
    used = [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    if used:
        f = global_leace(X["train"], A[:, used]); Z = {s: f(v) for s, v in X.items()}
    else:
        Z = X
    mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}
    best = None
    for C in armv3.CS:
        clf = FastLR(C, wpow=1.0).fit(Z["train"], y["train"]); v = armv3._score(y["val"], clf.predict_proba(Z["val"]))
        if best is None or v > best[0]:
            best = (v, {"eraser": "global_leace" if used else "none", "C": C, "flags_used": used, "val_score": v}, {s: clf.predict_proba(z) for s, z in Z.items()})
    return best[2], best[1]
