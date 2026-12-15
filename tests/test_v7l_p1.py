"""Unit tests for the P1 runner (PREREGISTRATION_V7L_P1.md): global vs within-class LEACE, lesion-level bootstrap, lesion-disjoint
fold ids. Run: pytest tests/test_v7l_p1.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/replication/v7l_p1")]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="LEACE code runs on CUDA (as armv4)")


def _toy(n=3000, seed=0):
    """Two classes; the flag is strongly class-correlated and also moves the features within class."""
    rng = np.random.default_rng(seed); y = rng.integers(0, 2, n)
    a = (rng.random(n) < np.where(y == 1, 0.8, 0.2)).astype(int)
    X = rng.normal(size=(n, 6)); X[:, 0] += 2.0 * y; X[:, 1] += 1.5 * a; X[:, 2] += 0.7 * a + 0.5 * y
    return X, y, a[:, None]


@cuda
def test_global_vs_within_class_leace_differ_and_each_erases_its_target():
    import common  # noqa: F401  (sets sys.path for armv4)
    import armv4, eraser
    X, y, A = _toy()
    Zg = eraser.global_leace(X, A)(X); Zw = armv4.leace(X, y, A)(X)
    assert np.abs(Zg - Zw).max() > 0.1                                       # the two erasers must differ on this toy
    Ac = A - A.mean(0); cov_g = (Zg - Zg.mean(0)).T @ Ac / len(X)
    assert np.abs(cov_g).max() < 1e-4                                         # global: no linear covariance with the flag
    cw = sum(((Zw[y == c] - Zw[y == c].mean(0)).T @ (A[y == c] - A[y == c].mean(0))) for c in (0, 1)) / len(X)
    assert np.abs(cw).max() < 1e-4                                            # within-class: none given the class
    cw_g = sum(((Zg[y == c] - Zg[y == c].mean(0)).T @ (A[y == c] - A[y == c].mean(0))) for c in (0, 1)) / len(X)
    assert np.abs(cw_g).max() > 1e-2                                          # global erasure leaves within-class covariance
    cov_w = (Zw - Zw.mean(0)).T @ Ac / len(X)
    assert np.abs(cov_w).max() > 1e-2                                         # within-class erasure leaves global covariance


@cuda
def test_global_leace_fit_matches_armv4_except_eraser():
    import common  # noqa: F401
    import armv4, eraser
    X, y, A = _toy(1200, 1); idx = {"train": np.arange(800), "val": np.arange(800, 1000), "test": np.arange(1000, 1200)}
    Xs = {s: X[i].astype(np.float32) for s, i in idx.items()}; ys = {s: y[i] for s, i in idx.items()}
    P0, c0 = eraser.fit(Xs, ys, None); P1, c1 = armv4.fit(Xs, ys, None, view="plain_masked", eraser="leace")
    assert c0["C"] == c1["C"] and np.allclose(P0["test"], P1["test"])     # no flag -> both are the plain balanced head
    P2, c2 = eraser.fit(Xs, ys, A[idx["train"]]); assert c2["eraser"] == "global_leace" and c2["flags_used"] == [0]


def test_bootstrap_keeps_lesions_together_and_matches_sklearn():
    import boot
    from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
    rng = np.random.default_rng(0); n, K = 400, 4
    lesion = rng.integers(0, 120, n); y = rng.integers(0, K, n); P = rng.dirichlet(np.ones(K), n); P[:, 0] = np.round(P[:, 0], 2)
    P = P / P.sum(1, keepdims=True)
    W = boot.lesion_weights(lesion, 50, np.random.default_rng(1)).cpu().numpy()
    for b in range(50):
        for l in np.unique(lesion):
            assert len(set(W[b, lesion == l])) == 1                          # every image of a lesion has the same weight
    assert np.allclose(W.sum(1) >= 0, True)
    # explicit resample == weights
    _, code = np.unique(lesion, return_inverse=True); L = code.max() + 1
    r = np.random.default_rng(7); draws = r.integers(0, L, L)
    ii = np.concatenate([np.flatnonzero(code == l) for l in draws])
    cnt = np.bincount(draws, minlength=L); w = cnt[code].astype(float)
    m = boot.metrics_w(y, P, torch.as_tensor(w[None], dtype=torch.float64, device=boot.DEV))
    yy, PP = y[ii], P[ii]; Yh = np.eye(K)[yy]; pres = Yh.sum(0) > 0
    assert np.isclose(float(m["wf1"][0]), f1_score(yy, PP.argmax(1), average="weighted"))
    assert np.isclose(float(m["bacc"][0]), balanced_accuracy_score(yy, PP.argmax(1)))
    assert np.isclose(float(m["auroc_w"][0]), roc_auc_score(Yh[:, pres], PP[:, pres], average="weighted"))
    assert np.isclose(float(m["auroc_m"][0]), roc_auc_score(Yh[:, pres], PP[:, pres], average="macro"))
    assert np.isclose(float(m["aupr_w"][0]), average_precision_score(Yh[:, pres], PP[:, pres], average="weighted"))
    assert np.isclose(float(m["aupr_m"][0]), average_precision_score(Yh[:, pres], PP[:, pres], average="macro"))
    yb = (y > 1).astype(int); Pb = np.c_[1 - P[:, 0], P[:, 0]]
    mb = boot.metrics_w(yb, Pb, torch.as_tensor(w[None], dtype=torch.float64, device=boot.DEV))
    assert np.isclose(float(mb["auroc"][0]), roc_auc_score(yb[ii], Pb[ii, 1]))
    assert np.isclose(float(mb["bacc"][0]), balanced_accuracy_score(yb[ii], Pb[ii, 1] > 0.5))


def test_fold_ids_never_overlap_by_lesion():
    import common
    rng = np.random.default_rng(0); n = 3000
    df = pd.DataFrame({"lesion_id": [f"L{i}" for i in rng.integers(0, 900, n)], "label": rng.integers(0, 5, n)})
    df["label"] = df.groupby("lesion_id").label.transform("first")
    fo = common.fold_ids(df)
    assert df.assign(f=fo).groupby("lesion_id").f.nunique().max() == 1      # each lesion in exactly one fold
    for k in range(5):
        idx = common.split_idx(df, fo, f"rs{k}"); les = {s: set(df.lesion_id.iloc[i]) for s, i in idx.items()}
        assert not (les["train"] & les["test"]) and not (les["train"] & les["val"]) and not (les["val"] & les["test"])
        assert sum(len(i) for i in idx.values()) == n


@pytest.mark.skipif(not Path("/workspace/data/p26_panderm/bcn/BCN20000/bcn20000.csv").exists(), reason="BCN20000 not on this machine")
def test_bcn_resplits_lesion_disjoint():
    import common
    df = common.load_df(); fo = common.fold_ids(df)
    for k in range(5):
        idx = common.split_idx(df, fo, f"rs{k}"); les = {s: set(df.lesion_id.iloc[i]) for s, i in idx.items()}
        assert not (les["train"] & les["test"]) and not (les["train"] & les["val"]) and not (les["val"] & les["test"])
