"""Pure training adapter for the exploratory X2-C / conditional X2-D study.

Pass the repository's core, x2_run.leace_state, x1.c_rows and vf.eligible.
Only S['trip'] and S['n_orig'] are read. No I/O or job launch.
"""
from dataclasses import dataclass
import numpy as np


def matrix(blocks, widths=None):
    arrays = [np.asarray(b, dtype=np.float64) for b in blocks]
    if not arrays or any(a.ndim != 2 or min(a.shape) < 1 or len(a) != len(arrays[0])
                         or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Invalid feature blocks')
    dims = tuple(a.shape[1] for a in arrays)
    if widths is not None and dims != tuple(widths):
        raise ValueError('Different feature layout')
    return np.concatenate(arrays, axis=1), dims


@dataclass
class Model:
    head: object
    widths: tuple
    mu: np.ndarray
    L: np.ndarray
    R: np.ndarray
    record: dict

    def transform(self, blocks):
        x, _ = matrix(blocks, self.widths)
        return np.split(x - ((x - self.mu) @ self.L) @ self.R,
                        np.cumsum(self.widths)[:-1], axis=1)

    def predict_proba(self, blocks):
        p = self.head.predict_proba(self.transform(blocks))
        if not np.isfinite(p).all():
            raise ArithmeticError('Nonfinite prediction')
        return p

    def state(self):
        out = dict(widths=np.asarray(self.widths), W=self.head.W, mu=self.mu,
                   L=self.L, R=self.R)
        for i, (m, s) in enumerate(self.head.stats):
            out['mean%d' % i], out['scale%d' % i] = m, s
        return out


def restore(core, state):
    widths = tuple(int(i) for i in state['widths'])
    h = core.PairHead(1., lam=0.)
    h.W = state['W']
    h.stats = [(state['mean%d' % i], state['scale%d' % i]) for i in range(len(widths))]
    return Model(h, widths, state['mu'], state['L'], state['R'], {})


def fit(core, leace_state, c_rows, eligible, S, ids_tr, C, mode='X2-C',
        *, c_verdict=None):
    if mode not in ('X2-C', 'X2-D') or not np.isfinite(C) or C <= 0:
        raise ValueError('Unknown mode or invalid frozen C')
    if mode == 'X2-D' and c_verdict != 'failed':
        raise PermissionError('X2-D requires a documented scientific failure of X2-C')
    B, y, orig, view, A = S['trip']
    n = int(S['n_orig'])
    y, orig, view, A, ids = map(np.asarray, (y, orig, view, A, ids_tr))
    if (n < 1 or ids.shape != (n,) or len(set(ids.astype(str))) != n
            or y.shape != (3*n,) or set(y) != {0, 1}
            or not np.issubdtype(y.dtype, np.integer)
            or not np.array_equal(y, np.tile(y[:n], 3))
            or not np.array_equal(orig, np.tile(np.arange(n), 3))
            or not np.array_equal(view, np.repeat([0, 1, 2], n))
            or A.ndim != 2 or A.shape[0] != 3*n or A.shape[1] < 1
            or not np.isin(A, [0, 1]).all() or not np.array_equal(A[:, 0], view != 0)
            or not np.array_equal(A[:, 1:], np.tile(A[:n, 1:], (3, 1)))
            or any(len(b) != 3*n for b in B)):
        raise ValueError('Training triplet layout, IDs, labels or flags inconsistent')
    blocks, yh, oh, rows = c_rows('C2', S, ids)
    if (not np.array_equal(oh, np.arange(n)) or not np.array_equal(yh,y[:n])
            or not np.array_equal(rows % n, oh) or np.any((rows < 0) | (rows >= 3*n))):
        raise ValueError('C2 order or training labels inconsistent')
    counts = np.stack([np.bincount(view[rows][yh == c], minlength=3) for c in (0,1)])
    if counts.min() < 3 or np.ptp(counts, axis=1).max() > 1:
        raise ValueError('Unbalanced views or inadequate support')
    # Freeze eligibility ONCE per original, never count augmented copies as support.
    used = [int(j) for j in eligible(A[rows], yh)]
    expected = [j for j in range(A.shape[1]) if all(
        np.sum((A[rows,j] == v) & (yh == c)) >= 3 for v in (0,1) for c in (0,1))]
    if used != expected or not used or used[0] != 0:
        raise ValueError('Eligibility disagrees with the original-level support rule')
    use_all = mode == 'X2-D' and len(used) > 1
    ix = np.arange(3*n) if use_all else rows
    z, widths = matrix(B if use_all else blocks)
    f = np.asarray(A[ix][:, used], dtype=float)
    ym = y[ix]
    mu, L, R, singular, rank = leace_state(z, ym, f, shrink=.1)
    if not 1 <= rank <= len(used) or not all(np.isfinite(x).all() for x in (mu,L,R,singular)):
        raise ArithmeticError('Invalid erasure map')
    centered = f.copy()
    for c in (0,1):
        centered[ym == c] -= f[ym == c].mean(axis=0)
    cross = z.T @ centered / len(z)
    residual = np.linalg.norm(cross - R.T @ (L.T @ cross))
    scale = np.linalg.norm(cross)
    if not np.isfinite(residual) or residual > 1e-8 * max(1., scale):
        raise ArithmeticError('Residual pooled within-class cross covariance')
    rec = dict(mode=mode, C=float(C), head_rows=n, map_rows=len(z), flags=used,
               rank=int(rank), singular_values=singular.tolist(), counts=counts.tolist(),
               residual_ratio=float(residual / max(scale, 1e-12)), identity_A=len(used)==1)
    m = Model(core.PairHead(float(C), lam=0.), widths, mu, L, R, rec)
    m.head.fit(m.transform(blocks), yh, oh, np.full(n, -1, dtype=int))
    failure = core.material_failure(m.head)
    if failure:
        raise RuntimeError(str(failure))
    rec.update(converged=bool(m.head.converged), iterations=int(m.head.n_iter))
    return m
