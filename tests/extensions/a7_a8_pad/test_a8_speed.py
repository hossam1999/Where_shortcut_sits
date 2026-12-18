"""A8 engineering speed-ups (2026-12-18) are bitwise-identical to the pre-change code: the single-pass gradient in PairHead.objective,
and the per-split caches in stages.fit8 (LEACE map, erased blocks, standardised training matrix).  Synthetic, CPU, CUDA hidden.
The reference implementations below are verbatim copies of the code before the change."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pytest
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/replication/extensions/a7_a8_pad"), str(ROOT / "scripts/replication/v11"), str(Path(__file__).resolve().parent)]
import core as X
import run as R                                       # noqa: F401
import data as Dt                                     # noqa: F401
import stages as St
from test_integrity import synth_raw


def objective_ref(self, flat, x, y, w, pairs, N):                  # PairHead.objective before 2026-12-18
    d = x.shape[1]; P = flat.reshape(d + 1, 2); W, b = P[:-1], P[-1]; Z = x @ W + b; lse = np.logaddexp(Z[:, 0], Z[:, 1])
    ce = lse - Z[np.arange(len(y)), y]; loss = float((w * ce).sum()) / N + float((W * W).sum()) / (2 * self.C * N)
    R_ = np.exp(Z - lse[:, None]); R_[np.arange(len(y)), y] -= 1.0; R_ *= (w / N)[:, None]
    G = np.vstack([x.T @ R_ + W / (self.C * N), R_.sum(0)[None]]); pen = 0.0
    if self.lam and len(pairs):
        m = Z[:, 1] - Z[:, 0]; c, i, o = pairs[:, 0], pairs[:, 1], pairs[:, 2]; di, do = m[c] - m[i], m[c] - m[o]
        pen = float((di ** 2 + do ** 2).sum()) / 2 / N; loss += self.lam * pen
        gm = np.zeros(len(m)); np.add.at(gm, c, di + do); np.add.at(gm, i, -di); np.add.at(gm, o, -do); gm *= self.lam / N
        gZ = np.c_[-gm, gm]; G = G + np.vstack([x.T @ gZ, gZ.sum(0)[None]])
    self._last = {"ce": float((w * ce).sum()) / N, "pen": pen, "reg": float((W * W).sum()) / (2 * self.C * N)}
    return loss, G.ravel()


class PairHeadRef(X.PairHead):
    objective = objective_ref
    def fit(self, blocks, y, orig, var, prep=None):
        assert prep is None; return super().fit(blocks, y, orig, var)


def fit8_ref(arm, S, C, lam, flags=None):                            # stages.fit8 before 2026-12-18 (PairHead -> PairHeadRef)
    from sklearn.metrics import roc_auc_score
    import vf as VFm
    erase, pen = St.ARMS8[arm]
    if arm == "T0":
        Bt, yt = S["t0"]; h = PairHeadRef(C).fit(Bt, yt, np.arange(len(yt)), -np.ones(len(yt), int)); f = None; h.used = []
    else:
        Bt, yt, orig, var, A = S["trip"]; A = A if flags is None else flags; f = None; used = VFm.eligible(A, yt) if erase else []
        if used:
            cut = np.cumsum([0] + [b.shape[1] for b in Bt]); fm = X.leace_dxd(np.concatenate(Bt, 1), yt, A[:, used])
            f = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(4)])(fm(np.concatenate(B, 1)))
            Bt = f(Bt)
        h = PairHeadRef(C, lam if pen else 0.0).fit(Bt, yt, orig, var); h.used = used
    tf = f or (lambda B: B)
    return h, tf, {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(tf(S["val"][v][0]))[:, 1])) for v in St.POS}


@pytest.mark.parametrize("lam", [0.0, 0.01, 1.0])
@pytest.mark.parametrize("n,d", [(30, 7), (300, 257)])
def test_objective_bitwise(lam, n, d):
    r = np.random.default_rng(n + d); N = n // 3; x = r.normal(size=(n, d)); y = r.integers(0, 2, n); orig = np.tile(np.arange(N), 3); var = np.repeat([0, 1, 2], N)
    w = 1.0 / np.bincount(orig)[orig]; pairs = X._triplets(orig, var); flat = r.normal(size=(d + 1) * 2) * 0.1
    a, b = X.PairHead(2.0, lam), PairHeadRef(2.0, lam)
    la, ga = a.objective(flat, x, y, w, pairs, N); lb, gb = b.objective(flat, x, y, w, pairs, N)
    assert la == lb and np.array_equal(ga, gb) and a._last == b._last


@pytest.fixture(scope="module")
def sets():
    return St.a8_sets("syn", raw=synth_raw(n_splits=2, n=(90, 40, 30), d=16, nat=True))


def _same_fit(new, ref):
    (h1, tf1, v1), (h2, tf2, v2) = new, ref
    assert np.array_equal(h1.W, h2.W) and h1.n_iter == h2.n_iter and h1.message == h2.message and h1.converged == h2.converged
    assert h1.components == h2.components and h1.used == h2.used and v1 == v2


@pytest.mark.parametrize("arm", list(St.ARMS8))
def test_fit8_bitwise_every_setting(sets, arm):
    for S in sets:
        for l in ((0.0,) if not St.ARMS8[arm][1] else St.LAMS):
            for c in St.CS:
                new, ref = St.fit8(arm, S, c, l), fit8_ref(arm, S, c, l); _same_fit(new, ref)
                B = S["test"]["inside"][0]; assert np.array_equal(new[0].predict_proba(new[1](B)), ref[0].predict_proba(ref[1](B)))


def test_select8_identical_and_leace_computed_once(sets, monkeypatch):
    calls = []; orig = X.leace_dxd
    monkeypatch.setattr(X, "leace_dxd", lambda *a, **k: calls.append(1) or orig(*a, **k))
    for S in sets:
        for arm in ("T2", "T4"):
            a, da = St.select8(S, arm); b, db = St.select8(S, arm, fit=fit8_ref)
            assert a == b and da == db
    assert len(calls) == 2 * (1 + 5 + 15)                    # new path: once per split (shared by T2 and T4); reference: once per setting


def test_cache_isolation(sets):
    S0, S1 = sets; h0 = St.fit8("T4", S0, 1.0, 0.1); h1 = St.fit8("T4", S1, 1.0, 0.1); h0b = St.fit8("T4", S0, 1.0, 0.1)
    assert St._PREP["S"] is S0 and np.array_equal(h0[0].W, h0b[0].W) and not np.array_equal(h0[0].W, h1[0].W)
    Bt, yt, orig, var, A = S0["trip"]; Af = A.copy(); Af[:5, 0] = 1 - Af[:5, 0]           # a different flag matrix gets its own LEACE
    _same_fit(St.fit8("T4", S0, 1.0, 0.1, flags=Af), fit8_ref("T4", S0, 1.0, 0.1, flags=Af))
    _same_fit(St.fit8("T4", S0, 1.0, 0.1), fit8_ref("T4", S0, 1.0, 0.1))
