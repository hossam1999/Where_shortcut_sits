"""Exploratory B4 on fixed post-transform features. No I/O or dataset imports.

The LDAM-inspired margin is in unscaled logit units, not the full LDAM-DRW
training pipeline. All arms use the BlockProbe sum-loss convention.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

ARMS = ('ce', 'uniform', 'b4', 'sqrt_weight')


def _labels(y, k):
    y = np.asarray(y)
    if (y.ndim != 1 or not np.issubdtype(y.dtype, np.integer)
            or k < 2 or not np.array_equal(np.unique(y), np.arange(k))):
        raise ValueError('Need integer labels and every declared class 0..K-1')
    return y


def design(y, k, arm):
    """Call only on training rows, one per original image."""
    y = _labels(y, k)
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    count = np.bincount(y, minlength=k).astype(float)
    prior = count / count.sum()
    margins = 0.5 * (count.min() / count) ** 0.25
    if arm == 'uniform':
        margins.fill(prior @ margins)
    elif arm != 'b4':
        margins.fill(0.)
    weights = count[y] ** -0.5 if arm == 'sqrt_weight' else np.ones(len(y))
    return prior, margins, weights / weights.mean()


def objective(theta, x, y, k, C, margins, weights):
    """Float64 multinomial objective and analytic gradient, intercept unpenalized."""
    params = theta.reshape(x.shape[1] + 1, k)
    W, b = params[:-1], params[-1]
    z = x @ W + b
    true = (np.arange(len(y)), y)
    z[true] -= margins[y]
    loss = weights @ (logsumexp(z, axis=1) - z[true]) + (0.5 / C) * (W*W).sum()
    residual = softmax(z, axis=1)
    residual[true] -= 1.
    residual *= weights[:, None]
    grad = np.vstack((x.T @ residual + W/C, residual.sum(axis=0)))
    return loss, grad.ravel()


@dataclass
class Head:
    params: np.ndarray
    prior: np.ndarray
    arm: str
    iterations: int

    def logits(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1]+1 != len(self.params) or not np.isfinite(x).all():
            raise ValueError('Invalid prediction features')
        return x @ self.params[:-1] + self.params[-1]

    def predict_proba(self, x):
        return softmax(self.logits(x), axis=1)

    def decide(self, x, tau):
        if tau not in (0., 0.5, 1.):
            raise ValueError('Use the locked B1 tau')
        return np.argmax(self.logits(x) - tau*np.log(self.prior), axis=1)


def fit(x, y, k, C, arm='b4'):
    x = np.asarray(x, dtype=np.float64)
    y = _labels(y, k)
    if (x.ndim != 2 or len(x) != len(y) or x.shape[1] == 0 or
            not np.isfinite(x).all() or not np.isfinite(C) or C <= 0):
        raise ValueError('Invalid training features or C')
    prior, margins, weights = design(y, k, arm)
    args = (x, y, k, C, margins, weights)
    start = np.zeros((x.shape[1]+1)*k)
    iterations = 0
    for limit in (500, 2000):
        result = minimize(objective, start, args=args, jac=True, method='L-BFGS-B',
                          options=dict(maxiter=limit, ftol=1e-10))
        iterations += int(result.nit)
        if result.success and np.isfinite(result.fun) and np.isfinite(result.x).all():
            return Head(result.x.reshape(-1, k), prior, arm, iterations)
        if 'ITERATIONS' not in str(result.message).upper():
            break
        start = result.x
    raise RuntimeError('Convergence failure: ' + str(result.message))


def b1_tau(ce_head, x_validation, y_validation):
    """Only for a new replication cohort without a saved B1 choice."""
    if ce_head.arm != 'ce':
        raise ValueError('Choose tau on the CE reference only')
    k = len(ce_head.prior)
    y = _labels(y_validation, k)
    if len(x_validation) != len(y):
        raise ValueError('Validation length mismatch')
    base = np.mean(ce_head.decide(x_validation, 0.) == y)
    candidates = []
    for tau in (0., 0.5, 1.):
        ok = ce_head.decide(x_validation, tau) == y
        if ok.mean() >= base - 0.010 - 1e-12:
            recall = np.bincount(y, weights=ok, minlength=k) / np.bincount(y)
            candidates.append((recall.mean(), -tau))
    return -max(candidates)[1]


def paired_bacc(y, pred, ref, groups, k, *, strata, draws=10000, seed=20261215):
    """Paired cluster bootstrap for pooled image-level BACC, one cohort at a time.

    Pass one row per test image (PAD pooled held-out predictions). Cluster
    labels must be complete. Use held-out fold as strata for PAD, and
    a constant vector for a single HAM test split. No repeated test splits.
    """
    y = _labels(y, k)
    pred, ref, groups = (np.asarray(v) for v in (pred, ref, groups))
    if any(a.shape != y.shape for a in (pred, ref, groups)):
        raise ValueError('Misaligned rows')
    for a in (pred, ref):
        if not np.issubdtype(a.dtype, np.integer) or (a < 0).any() or (a >= k).any():
            raise ValueError('Invalid predicted class')
    if any(str(v).strip().lower() in ('', 'nan', 'none', '<na>', 'nat') for v in groups):
        raise ValueError('Missing cluster id')
    strata = np.asarray(strata)
    if strata.shape != y.shape or any(str(v).strip().lower() in ('', 'nan', 'none', '<na>', 'nat') for v in strata):
        raise ValueError('Invalid strata')
    _, first, idx = np.unique(groups, return_index=True, return_inverse=True)
    if not np.array_equal(strata[first][idx], strata):
        raise ValueError('Group belongs to more than one stratum')
    pools = [np.flatnonzero(strata[first] == f) for f in np.unique(strata)]
    n = idx.max()+1
    if n < 2 or draws < 1:
        raise ValueError('Insufficient clusters or draws')
    ct = np.zeros((n, k), dtype=np.int64)
    diff = np.zeros_like(ct)
    np.add.at(ct, (idx, y), 1)
    np.add.at(diff, (idx, y), (pred == y).astype(int) - (ref == y).astype(int))
    rng = np.random.default_rng(seed)
    out = np.full(draws, np.nan)
    for i in range(draws):
        sample = np.concatenate([pool[rng.integers(len(pool), size=len(pool))] for pool in pools])
        w = np.bincount(sample, minlength=n)
        den = w @ ct
        if den.min() > 0:
            out[i] = np.mean((w @ diff)/den)
    return float(np.mean(diff.sum(0)/ct.sum(0))), out
