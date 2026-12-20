"""Exploratory binary X2 adapter for X1. No data loading, file writes or job launches.
Call fit_split with TRAINING-only C2 blocks selected by x1.c_rows.
core is scripts/replication/extensions/a7_a8_pad/core.py from the repository.
"""
from dataclasses import dataclass
import numpy as np


def _matrix(blocks, dims=None):
    arrays = [np.asarray(z, dtype=np.float64) for z in blocks]
    if not arrays or any(a.ndim != 2 or not min(a.shape) or len(a) != len(arrays[0])
                         or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Empty, misaligned or nonfinite blocks")
    widths = tuple(a.shape[1] for a in arrays)
    if dims is not None and widths != dims:
        raise ValueError("Wrong feature layout")
    return np.concatenate(arrays, axis=1), widths


def training_flags(y, view, mode):
    """Clean, inside, outside coded as 0, 1, 2. No clinical flags."""
    y, view = np.asarray(y), np.asarray(view)
    if (y.ndim != 1 or y.shape != view.shape
            or not all(np.issubdtype(a.dtype, np.integer) for a in (y, view))
            or set(y) != {0, 1} or set(view) != {0, 1, 2}):
        raise ValueError("Expected binary labels and three views")
    counts = np.array([np.bincount(view[y == c], minlength=3) for c in (0,1)])
    if counts.min() < 3 or np.ptp(counts, axis=1).max() > 1:
        raise ValueError("Insufficient support or unbalanced C2 assignment")
    present = (view != 0).astype(float)
    location = (view == 1).astype(float) - (view == 2).astype(float)
    if mode == "C2":
        return np.empty((len(y), 0))
    if mode == "presence":
        return present[:, None]
    if mode == "X2":
        return np.column_stack((present, location))
    raise ValueError("Unknown mode")


@dataclass
class Model:
    head: object
    mapping: object
    widths: tuple
    residual_ratio: float

    def transform(self, blocks):
        if self.mapping is None:
            _matrix(blocks, self.widths)
            return list(blocks)
        features, _ = _matrix(blocks, self.widths)
        mapped = self.mapping(features)
        return np.split(mapped, np.cumsum(self.widths)[:-1], axis=1)

    def predict_proba(self, blocks):
        return self.head.predict_proba(self.transform(blocks))


def _cross(x, y, flags):
    """Pooled within-class cross covariance, prior to PairHead normalization."""
    d = np.zeros((x.shape[1], flags.shape[1]))
    for c in (0, 1):
        f = flags[y == c]
        d += x[y == c].T @ (f - f.mean(axis=0))
    return d / len(y)


def fit_split(core, blocks, y, orig, rows, C, mode="X2"):
    """blocks, y, orig, rows = x1.c_rows('C2', S, ids_tr). Use C2's frozen C."""
    y, orig, rows = map(np.asarray, (y, orig, rows))
    n = len(y)
    if (n == 0 or not np.isfinite(C) or C <= 0 or rows.shape != (n,)
            or not np.issubdtype(rows.dtype, np.integer)
            or not np.array_equal(orig, np.arange(n))
            or not np.array_equal(rows % n, orig)):
        raise ValueError("Expected one C2 view per original, in order, and C > 0")
    flags = training_flags(y, rows // n, mode)
    z, widths = _matrix(blocks)
    if len(z) != n:
        raise ValueError("Feature count mismatch")
    mapping, ratio = None, 0.
    if flags.shape[1]:
        mapping = core.leace_dxd(z, y, flags, shrink=0.1)
        before = np.linalg.norm(_cross(z, y, flags))
        after = np.linalg.norm(_cross(mapping(z), y, flags))
        ratio = float(after / max(before, 1e-12))
        if not np.isfinite(ratio) or after > 1e-8 * max(1., before):
            raise ArithmeticError("Check pooled cross-covariance residual")
    model = Model(None, mapping, widths, ratio)
    model.head = core.PairHead(float(C), lam=0.).fit(
        model.transform(blocks), y, orig, np.full(n, -1, dtype=int))
    failure = core.material_failure(model.head)
    if failure:
        raise RuntimeError(str(failure))
    return model
