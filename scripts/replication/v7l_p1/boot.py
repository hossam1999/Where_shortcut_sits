"""Lesion-level paired bootstrap within fixed folds (PREREGISTRATION_V7L_P1.md, Statistics) and the metrics it resamples.

Resampling lesions with replacement and keeping every image of a sampled lesion is the same as giving image i the integer
weight c_l (the number of times its lesion l was drawn). The metrics below therefore take a (B x n) weight matrix and return B
values at once on the GPU; with weights from an explicit resample they equal scikit-learn's value on that resample
(tests/test_v7l_p1.py checks this). Engineering only: the resampling scheme is the registered one.
Per replicate the metric is computed per fold on its resample and averaged equally over folds; 10,000 replicates, seed
20261215; the same lesion draws are used for every arm (paired)."""
import numpy as np, torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 20261215


def lesion_weights(lesion, B, rng):
    """lesion: n lesion ids of one test fold. Returns (B x n) float64 tensor of image weights (all images of a lesion share one)."""
    _, code = np.unique(np.asarray(lesion), return_inverse=True); L = int(code.max()) + 1
    draws = torch.as_tensor(rng.integers(0, L, (B, L)), device=DEV)
    cnt = torch.zeros(B, L, dtype=torch.float64, device=DEV).scatter_add_(1, draws, torch.ones(B, L, dtype=torch.float64, device=DEV))
    return cnt[:, torch.as_tensor(code, device=DEV)]


def _t(a, dtype=torch.float64):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=DEV)


def _auc(score, pos, W):
    """Weighted one-vs-rest AUROC (ties count 1/2) for one class; score (n,), pos (n,) bool, W (B, n). Returns (B,)."""
    o = torch.argsort(score); s = score[o]; p = pos[o]; Wo = W[:, o]
    _, u = torch.unique_consecutive(s, return_inverse=True); U = int(u.max()) + 1
    wp, wn = Wo * p, Wo * (~p)
    Nu = torch.zeros(W.shape[0], U, dtype=W.dtype, device=DEV).index_add_(1, u, wn)
    below = torch.cumsum(Nu, 1) - Nu
    num = (wp * (below[:, u] + 0.5 * Nu[:, u])).sum(1); P, N = wp.sum(1), wn.sum(1)
    return num / (P * N)


def _ap(score, pos, W):
    """Weighted average precision (scikit-learn's step-wise definition) for one class. Returns (B,)."""
    o = torch.argsort(score, descending=True); s = score[o]; p = pos[o]; Wo = W[:, o]
    _, u = torch.unique_consecutive(s, return_inverse=True); U = int(u.max()) + 1
    tp = torch.zeros(W.shape[0], U, dtype=W.dtype, device=DEV).index_add_(1, u, Wo * p)
    al = torch.zeros(W.shape[0], U, dtype=W.dtype, device=DEV).index_add_(1, u, Wo)
    ctp, cal = torch.cumsum(tp, 1), torch.cumsum(al, 1)
    prec = torch.nan_to_num(ctp / cal, nan=0.0); rec = ctp / ctp[:, -1:]
    dr = torch.diff(rec, dim=1, prepend=torch.zeros_like(rec[:, :1]))
    return (dr * prec).sum(1)


def metrics_w(y, P, W, which=("wf1", "bacc", "auroc_w", "auroc_m", "aupr_w", "aupr_m")):
    """y (n,) int, P (n, K) probabilities, W (B, n) weights (or None = all ones). Returns {metric: (B,) tensor}.
    Multi-class: W-F1 / BACC on argmax; AUROC / AUPR one-vs-rest, class-support weighted (_w) or macro (_m) over classes present.
    Binary (K = 2): 'auroc' = AUROC of P[:, 1]; W-F1 / BACC at argmax (= P[:, 1] > 0.5). Also 'err' (error rate) and 'recall_c'."""
    y = np.asarray(y).astype(int); P = np.asarray(P, dtype=np.float64); n, K = P.shape
    if W is None: W = torch.ones(1, n, dtype=torch.float64, device=DEV)
    yt = torch.as_tensor(y, device=DEV); Pt = _t(P); pr = Pt.argmax(1)
    Y = torch.nn.functional.one_hot(yt, K).bool(); Pr = torch.nn.functional.one_hot(pr, K).bool()
    sup = W @ Y.double(); tp = W @ (Y & Pr).double(); pp = W @ Pr.double()          # (B, K)
    out = {}
    present = sup > 0
    f1 = torch.where(sup + pp > 0, 2 * tp / (sup + pp).clamp(min=1e-300), torch.zeros_like(tp))
    out["wf1"] = (f1 * sup).sum(1) / sup.sum(1)
    rec = torch.where(present, tp / sup.clamp(min=1e-300), torch.zeros_like(tp))
    out["bacc"] = rec.sum(1) / present.sum(1)
    out["err"] = 1 - tp.sum(1) / sup.sum(1)
    for c in range(K): out[f"recall_{c}"] = torch.where(present[:, c], rec[:, c], torch.full_like(rec[:, c], float("nan")))
    need_auc = any(m.startswith("auroc") for m in which); need_ap = any(m.startswith("aupr") for m in which)
    if K == 2:
        if need_auc: out["auroc"] = _auc(Pt[:, 1], Y[:, 1], W)
        if need_ap: out["aupr"] = _ap(Pt[:, 1], Y[:, 1], W)
    else:
        for name, fn, need in (("auroc", _auc, need_auc), ("aupr", _ap, need_ap)):
            if not need: continue
            V = torch.stack([fn(Pt[:, c], Y[:, c], W) if Y[:, c].any() else torch.zeros(W.shape[0], dtype=W.dtype, device=DEV) for c in range(K)], 1)
            V = torch.nan_to_num(V, nan=0.0)
            out[f"{name}_w"] = (V * sup).sum(1) / sup.sum(1)
            out[f"{name}_m"] = (V * present).sum(1) / present.sum(1)
    return out


def point(y, P):
    """Unresampled metric values (floats)."""
    return {k: float(v[0]) for k, v in metrics_w(y, P, None).items()}


class FoldBoot:
    """Fixed lesion draws for a set of test folds; reused for every arm and contrast (paired)."""

    def __init__(self, folds, B=10000, seed=SEED):
        """folds: list of (y, lesion) per test fold, in fold order."""
        rng = np.random.default_rng(seed); self.y = [np.asarray(f[0]) for f in folds]; self.B = B
        self.W = [lesion_weights(f[1], B, rng) for f in folds]

    def dist(self, probs):
        """probs: list of (n_k x K) per fold. Returns {metric: (B,) numpy} of the fold-averaged metric over replicates."""
        per = [metrics_w(y, P, W) for y, P, W in zip(self.y, probs, self.W)]
        return {m: torch.stack([p[m] for p in per]).mean(0).cpu().numpy() for m in per[0]}

    def contrast(self, probs_a, probs_b, alpha=0.025):
        """Paired difference a - b. Returns {metric: dict(a, b, diff, lo, hi, lo95, hi95, p)}; lo/hi = 100(1 - alpha) % interval."""
        da, db = self.dist(probs_a), self.dist(probs_b); out = {}
        for m in da:
            pa = float(np.mean([point(y, P)[m] for y, P in zip(self.y, probs_a)]))
            pb = float(np.mean([point(y, P)[m] for y, P in zip(self.y, probs_b)]))
            d = da[m] - db[m]; d = d[np.isfinite(d)]
            if len(d) == 0: continue
            out[m] = {"val_a": pa, "val_b": pb, "diff": pa - pb, "lo": float(np.percentile(d, 100 * alpha / 2)), "hi": float(np.percentile(d, 100 * (1 - alpha / 2))),
                      "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
                      "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
        return out

    def interval(self, probs, alpha=0.025):
        """Single-arm fold-averaged metric with interval."""
        da = self.dist(probs); out = {}
        for m in da:
            v = float(np.mean([point(y, P)[m] for y, P in zip(self.y, probs)])); d = da[m][np.isfinite(da[m])]
            out[m] = {"value": v, "lo": float(np.percentile(d, 100 * alpha / 2)), "hi": float(np.percentile(d, 100 * (1 - alpha / 2)))}
        return out
