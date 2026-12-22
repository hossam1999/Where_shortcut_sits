"""Rows, order, labels and versions against A74's saved T4 predictions and T4's own training sets."""
import numpy as np, pandas as pd, pytest
import pl, lc
from conftest import have, tagged


@have
@pytest.mark.parametrize("ds", lc.DATASETS)
def test_test_rows_equal_t4s(ds):
    d = pl.table(ds); X = tagged(d); X = {v: a for v, a in X.items()}; W = {f"{a}|{q}": z for a in pl.ARMS for q, z in (("w", np.array([[0, 0], [1e-4, 1]], np.float32)), ("b", np.zeros(2, np.float32)))}
    P = pd.concat([pl.predict_fold(d, X, k, W) for k in range(5)]); T = pl.t4_rows(ds); cols = ["fold", "image", "group", "label", "marked"]
    for a in pl.ARMS:
        for v in pl.VERS: p, t = P[(P.classifier == a) & (P.version == v)], T[T.version == v]; assert (p[cols].astype(str).to_numpy() == t[cols].astype(str).to_numpy()).all() and len(p) == len(d)


@have
@pytest.mark.parametrize("ds", lc.DATASETS)
def test_training_rows_equal_t4s_and_never_test_rows(ds, m):
    d = pl.table(ds); X = tagged(d); z = np.zeros((len(d), 4, 1), np.float32); W = {v: z + np.arange(len(d))[:, None, None] + 0.1 * j for j, v in enumerate(("clean", "inside", "outside"))}
    F = lc.Feats(W, {v: np.zeros((len(d), 1), np.float32) for v in ("clean", "inside", "outside")}, d); code = {"clean": 0, "inside": 1, "outside": 2}
    for k in range(5):
        S = m.St.a8_sets("loc_confirm", raw=[lc.raw_split(F, k, False)])[0]; B, y3, orig, var, _ = S["trip"]; r = lc.split_rows(d.fold.to_numpy(), k); held = set(r["test"]) | set(r["val"]); assert not held & set(r["train"])
        A, y, q = pl.train_set(d, X, k, "P-3v"); assert (y == y3).all() and (A[:, 1] == var).all() and np.allclose(B[0][:, 0], A[:, 0] + 0.1 * A[:, 1], atol=1e-3); assert (np.bincount(q, minlength=len(d))[r["train"]] == 3).all() and len(q) == 3 * len(r["train"])
        for arm, v in (("P-in", "inside"), ("P-out", "outside"), ("P-clean", "clean")):
            A, y, q = pl.train_set(d, X, k, arm); assert (q == r["train"]).all() and (A[:, 0] == q).all() and (y == d.y.to_numpy()[q]).all(); mk = d.pres_corr.to_numpy().astype(bool)[q]; assert (A[:, 1] == np.where(mk & (v != "clean"), code[v], 0)).all()


@have
@pytest.mark.parametrize("ds", lc.DATASETS)
def test_a74_inputs_are_the_frozen_ones(ds): pl.check_a74(ds)
