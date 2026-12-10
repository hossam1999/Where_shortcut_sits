"""Arm v7L building blocks (scripts/replication/arm_v3): within-class LEACE erasure, ring-zoom geometry and the head's flag rule."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("arm v7L heads run on the GPU", allow_module_level=True)
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "replication" / "arm_v3"), str(ROOT / "scripts" / "round8"),
                str(ROOT / "scripts" / "replication" / "p26_panderm")]
armv4 = pytest.importorskip("armv4")
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def _data(n, rev, rng):
    y = rng.integers(0, 2, n); p = np.where(y == 1, 0.1, 0.9) if rev else np.where(y == 1, 0.9, 0.1)
    a = (rng.random(n) < p).astype(int); X = rng.normal(size=(n, 40))
    X[:, 0] += y; X[:, 1] += 3 * a; X[:, 2] += 1.5 * a + 0.5 * X[:, 1]
    return X, y, a


def test_leace_removes_within_class_linear_artifact_information():
    rng = np.random.default_rng(0); Xt, yt, at = _data(4000, False, rng); Xs, ys, as_ = _data(4000, True, rng)
    f = armv4.leace(Xt, yt, at[:, None], shrink=0.0); Zt, Zs = f(Xt), f(Xs)
    for c in (0, 1):
        g = LogisticRegression(max_iter=3000).fit(Zt[yt == c], at[yt == c])
        assert abs(roc_auc_score(as_[ys == c], g.decision_function(Zs[ys == c])) - 0.5) < 0.1
    raw = roc_auc_score(ys, LogisticRegression(max_iter=3000).fit(Xt, yt).decision_function(Xs))
    era = roc_auc_score(ys, LogisticRegression(max_iter=3000).fit(Zt, yt).decision_function(Zs))
    assert raw < 0.4 and era > 0.65      # the shortcut flips the raw model on reversed data, not the erased one


def test_ring_zoom_crops_around_the_lesion_box_with_margin():
    armv7 = pytest.importorskip("armv7")
    a = np.zeros((400, 400, 3), np.uint8); m = np.zeros((224, 224), np.uint8); m[100:124, 100:124] = 1   # box = 24/224 of the side
    z = armv7.ring_zoom(a, m)
    assert z.size[0] == z.size[1] == round(0.25 * 400)        # small lesion -> minimum side 1/4 of the image
    m2 = np.zeros((224, 224), np.uint8); m2[20:200, 40:180] = 1
    assert armv7.ring_zoom(a, m2).size[0] == round(180 / 224 * 1.3 * 400)


def test_head_ignores_flags_without_support_in_every_class():
    rng = np.random.default_rng(1); X, y, a = _data(600, False, rng)
    A = np.c_[a, (y == 1).astype(int)]                       # 2nd flag never occurs with y = 0 -> unusable
    sets = {"train": X[:400], "val": X[400:500], "test": X[500:]}; ys = {"train": y[:400], "val": y[400:500], "test": y[500:]}
    armv4.VIEWS["all"] = slice(None)
    P, ch = armv4.fit(sets, ys, A[:400], view="all", eraser="leace")
    assert ch["flags_used"] == [0] and P["test"].shape == (100, 2) and np.allclose(P["test"].sum(1), 1)
