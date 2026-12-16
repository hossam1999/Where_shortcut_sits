"""v11 head: frozen feature blocks -> one multinomial softmax (docs/PREREGISTRATION_V11.md). Generalises the author's prototype
`v11_probe.py` (FusionProbe: whole block g, local block l, weight alpha * q) to any list of blocks with fixed weights; the objective,
standardisation, L2 normalisation, zero init and L-BFGS-B settings are the prototype's. The objective / gradient may be evaluated on
the GPU in float64 (`device`), numerically the same function (checked against the prototype in tests/test_v11.py).

    x_i = [w_1 q_1i unit((B1_i - mu_1) / sd_1) || ... || w_m q_mi unit((Bm_i - mu_m) / sd_m)]
    loss = sum_i CE(x_i W + b, y_i) + ||W||_F^2 / (2 C)  [+ strength / (len(paired) K) * 1/2 sum ||H(delta W)||^2]
"""
import numpy as np, torch
from scipy.optimize import minimize
from scipy.special import softmax


def stability(probability, low=0.4, high=0.6):
    """Threshold-mask IoU per input (author's prototype). Feed foreground probabilities BEFORE fallback; empty or full mask at 0.5 -> 0."""
    p = np.asarray(probability)
    if p.ndim != 3 or not 0 < low < .5 < high < 1: raise ValueError("Use N,H,W probability maps and thresholds around 0.5")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1: raise ValueError("Invalid probability maps")
    p = p.reshape(len(p), -1); q = (p > high).sum(1) / np.maximum((p > low).sum(1), 1); n = (p > .5).sum(1)
    return np.where((n == 0) | (n == p.shape[1]), 0., q)


def _block(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all() or min(a.shape) == 0: raise ValueError("Expected a finite nonempty two-dimensional block")
    return a


def objective(flat, x, y, k, C, paired=(), strength=0.0):
    """Prototype objective (numpy, float64). Returns (loss, grad)."""
    from scipy.special import logsumexp
    P = flat.reshape(x.shape[1] + 1, k); W, b = P[:-1], P[-1]; z = x @ W + b; ix = np.arange(len(y)), y
    loss = (logsumexp(z, axis=1) - z[ix]).sum() + (.5 / C) * np.sum(W * W)
    r = softmax(z, axis=1); r[ix] -= 1.; g = x.T @ r + W / C
    if strength:
        s = strength / (len(paired) * k)
        for d in paired:
            df = d @ W; df -= df.mean(1, keepdims=True); loss += .5 * s * np.sum(df ** 2); g += s * (d.T @ df)
    return loss, np.vstack([g, r.sum(0)]).ravel()


class _TorchObjective:
    def __init__(self, x, y, k, C, paired, strength, device):
        self.d = device; t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)
        self.x, self.y, self.k, self.C, self.s = t(x), torch.as_tensor(y, device=device), k, C, strength
        self.paired = [t(p) for p in paired]
    def __call__(self, flat):
        P = torch.as_tensor(flat, dtype=torch.float64, device=self.d).reshape(self.x.shape[1] + 1, self.k); W, b = P[:-1], P[-1]
        z = self.x @ W + b; lse = torch.logsumexp(z, 1); n = len(self.y)
        loss = (lse - z[torch.arange(n, device=self.d), self.y]).sum() + (.5 / self.C) * (W * W).sum()
        r = torch.softmax(z, 1); r[torch.arange(n, device=self.d), self.y] -= 1.; g = self.x.T @ r + W / self.C
        if self.s:
            s = self.s / (len(self.paired) * self.k)
            for d in self.paired:
                df = d @ W; df = df - df.mean(1, keepdim=True); loss = loss + .5 * s * (df ** 2).sum(); g = g + s * (d.T @ df)
        return float(loss), torch.vstack([g, r.sum(0)[None]]).ravel().cpu().numpy()


class BlockProbe:
    """weights: one fixed weight per block (e.g. [1, alpha]); quality blocks: indices of blocks multiplied by per-image q."""
    def __init__(self, weights, C=1.0, q_blocks=(), strength=0.0, maxiter=500, ftol=1e-10, device="cuda"):
        if any(w < 0 for w in weights) or C <= 0 or strength < 0 or maxiter < 1: raise ValueError("Invalid hyperparameters")
        self.w, self.C, self.qb, self.strength, self.maxiter, self.ftol = list(map(float, weights)), float(C), set(q_blocks), strength, maxiter, ftol
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"

    def fit_stats(self, blocks):
        self.stats = [(a.mean(0), np.maximum(a.std(0), 1e-6)) for a in map(_block, blocks)]; return self

    def features(self, blocks, q=None):
        if len(blocks) != len(self.stats): raise ValueError("Number of blocks changed")
        n = len(blocks[0]); q = np.ones(n) if q is None else np.asarray(q, dtype=float)
        if q.shape != (n,) or not np.all((q >= 0) & (q <= 1)): raise ValueError("Misaligned blocks or invalid quality")
        out = []
        for j, (a, (mu, sd)) in enumerate(zip(map(_block, blocks), self.stats)):
            if a.shape[1] != len(mu): raise ValueError("Feature dimension changed")
            if len(a) != n: raise ValueError("Misaligned blocks")
            z = (a - mu) / sd; z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            out.append(self.w[j] * (q[:, None] if j in self.qb else 1.0) * z)
        return np.concatenate(out, 1)

    def fit(self, blocks, y, q=None, paired_views=()):
        self.fit_stats(blocks); x = self.features(blocks, q); y = np.asarray(y)
        if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer): raise ValueError("Use aligned integer labels")
        k = int(y.max()) + 1
        if len(np.unique(y)) < 2 or not np.array_equal(np.unique(y), np.arange(k)): raise ValueError("Expected consecutive classes from zero")
        deltas = []
        if self.strength:
            for bl, qq in paired_views:
                o = self.features(bl, qq)
                if o.shape != x.shape: raise ValueError("Paired views require one row per training recipient")
                deltas.append(o - x)
            if not deltas: raise ValueError("No paired training examples")
        f = _TorchObjective(x, y, k, self.C, deltas, self.strength, self.device)
        res = minimize(f, np.zeros((x.shape[1] + 1) * k), jac=True, method="L-BFGS-B", options=dict(maxiter=self.maxiter, ftol=self.ftol))
        self.converged, self.n_iter, self.message = bool(res.success), int(res.nit), str(res.message)
        if not res.success and "ITERATIONS" in self.message.upper():                       # numerical retry: more iterations, same objective
            res = minimize(f, res.x, jac=True, method="L-BFGS-B", options=dict(maxiter=4 * self.maxiter, ftol=self.ftol))
            self.converged, self.n_iter, self.message = bool(res.success), self.n_iter + int(res.nit), "retry: " + str(res.message)
        self.weights = res.x.reshape(x.shape[1] + 1, k); self.k = k; return self

    def predict_proba(self, blocks, q=None):
        x = self.features(blocks, q); return softmax(x @ self.weights[:-1] + self.weights[-1], axis=1)
