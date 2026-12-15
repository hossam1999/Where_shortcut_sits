"""Engineering-only: run the heads on the CPU so that fits do not starve behind GPU feature extraction (STATUS.md, 2026-12-15).
Activated by FIT_DEVICE=cpu before common.py is imported. The classes / functions below are fastlr.FastLR and armv4.leace copied
line for line with the device as a parameter; objective, solver (torch L-BFGS, strong Wolfe, float64, tol 1e-6), shrinkage and
selection are unchanged. Frozen files are not edited; the module attributes are swapped at import time."""
import os
import numpy as np, torch

DEV = os.environ.get("FIT_DEVICE", "cuda")   # cuda | cpu | auto (auto: read the device file before every fit)
DEVFILE = os.environ.get("FIT_DEVICE_FILE", "/workspace/fit_device")


def dev():
    if DEV != "auto": return DEV
    try: return "cuda" if open(DEVFILE).read().strip() == "cuda" else "cpu"
    except OSError: return "cpu"


class FastLR:
    def __init__(self, C=1.0, max_iter=500, wpow=1.0):
        self.C, self.max_iter, self.wpow = C, max_iter, wpow

    def fit(self, X, y):
        DEV = self.dev = dev()
        X = torch.as_tensor(X, dtype=torch.float64, device=DEV); y = torch.as_tensor(y, dtype=torch.long, device=DEV)
        K = int(y.max()) + 1; n = len(y); cnt = torch.bincount(y, minlength=K).double()
        w = ((n / (K * cnt.clamp(min=1))) ** self.wpow)[y]
        W = torch.zeros(X.shape[1], K, dtype=torch.float64, device=DEV, requires_grad=True)
        b = torch.zeros(K, dtype=torch.float64, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=self.max_iter, tolerance_grad=1e-6, tolerance_change=1e-12,
                                history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = self.C * (w * torch.nn.functional.cross_entropy(X @ W + b, y, reduction="none")).sum() + 0.5 * (W * W).sum()
            loss.backward(); return loss
        opt.step(closure)
        self.W, self.b = W.detach(), b.detach(); return self

    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        return torch.softmax(X @ self.W + self.b, 1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def leace(Xtr, y, A, shrink=0.1):
    """armv4.leace with the device as a parameter."""
    DEV = dev()
    X = torch.as_tensor(Xtr, dtype=torch.float64, device=DEV); A = torch.as_tensor(A, dtype=torch.float64, device=DEV)
    yy = torch.as_tensor(y, device=DEV); Xr = X.clone(); Ar = A.clone()
    for c in torch.unique(yy):
        m = yy == c; Xr[m] -= X[m].mean(0); Ar[m] -= A[m].mean(0)
    mu = X.mean(0); n, d = Xr.shape
    S = Xr.T @ Xr / n; S = (1 - shrink) * S + shrink * torch.trace(S) / d * torch.eye(d, device=DEV, dtype=torch.float64)
    l, V = torch.linalg.eigh(S); l = l.clamp(min=1e-12)
    Wh = (V * l.rsqrt()) @ V.T; Wi = (V * l.sqrt()) @ V.T
    U, s, _ = torch.linalg.svd(Wh @ (Xr.T @ Ar / n), full_matrices=False); U = U[:, s > 1e-10 * s.max().clamp(min=1e-30)]
    Pm = Wh @ U @ U.T @ Wi
    def f(Z):
        Zt = torch.as_tensor(Z, dtype=torch.float64, device=DEV); return (Zt - (Zt - mu) @ Pm).float().cpu().numpy()
    return f


def install():
    if DEV == "cuda": return
    torch.set_num_threads(int(os.environ.get("FIT_THREADS", "4")))
    import fastlr; fastlr.FastLR = FastLR
    import armv4; armv4.leace = leace; armv4.FastLR = FastLR
    import armv3, eraser; armv3.FastLR = FastLR; eraser.FastLR = FastLR
