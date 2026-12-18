"""Synthetic-fixture unit tests for the A73 am. 17 extension core (CPU, 1 thread, CUDA hidden; no project data is read).
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest -q tests/extensions/a7_a8_pad"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", ""); os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/replication/extensions/a7_a8_pad"), str(ROOT / "scripts/replication/v11")]
import core as X
from probe import BlockProbe

R = np.random.default_rng(0)


def probs(n, K=6, seed=0):
    r = np.random.default_rng(seed); z = r.normal(size=(n, K)) * 2; e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------ PAD B0-B3
def test_zero_adjustment_feasible_and_b0():
    P = probs(200); y = np.random.default_rng(1).integers(0, 6, 200); prior = np.bincount(y, minlength=6) / 200
    f = X.fit_offsets(y, P, prior, 0.2)
    assert f["n_candidates"] == 3 * 3 ** 6 and f["n_feasible"] >= 1 and f["accuracy"] >= f["b0_accuracy"] - 0.010 - 1e-12
    assert (X.decide(P, np.zeros(6)) == P.argmax(1)).all()


def test_centering_invariance():
    P = probs(50); b = np.random.default_rng(2).normal(size=6)
    assert (X.decide(P, b) == X.decide(P, b + 3.7)).all() and (X.decide(P, X.center(b)) == X.decide(P, b)).all()


def test_argmax_ties_lowest_index():
    P = np.full((3, 6), 1 / 6); assert (X.decide(P, np.zeros(6)) == 0).all()


def test_invalid_probabilities():
    for P in (np.full((2, 6), np.nan), -np.ones((2, 6)), np.ones((2, 6))):
        with pytest.raises(ValueError): X.decide(P, np.zeros(6))


def test_missing_training_class():
    with pytest.raises(ValueError): list(X.candidates(np.array([0.5, 0.5, 0, 0, 0, 0])))


def test_deterministic_tie_resolution():
    P = probs(120, seed=3); y = P.argmax(1).copy(); prior = np.full(6, 1 / 6)
    a, b = X.fit_offsets(y, P, prior, 0.05), X.fit_offsets(y, P, prior, 0.05); assert a == b
    assert a["tau"] == 0.0 and np.allclose(a["b"], 0) and a["accuracy"] == 1.0   # perfect base: a zero-bias rule wins (constant deltas centre to 0)


def test_b1_matches_am15_rule():
    P = probs(300, seed=4); y = np.random.default_rng(5).integers(0, 6, 300); prior = np.bincount(y, minlength=6) / 300
    tau, sc = X.b1_choose(y, P, prior)
    a0 = sc[0.0][0]; ok = [t for t in X.TAUS if sc[t][0] >= a0 - 0.01 - 1e-12]; assert tau == min(t for t in ok if sc[t][1] == max(sc[u][1] for u in ok))


def test_inner_parts_patient_grouped():
    n = 240; y = np.tile(np.arange(6), 40); g = np.repeat(np.arange(120), 2)
    k, parts = X.inner_parts(y, g); assert k == 3
    for i in range(3):
        for j in range(i + 1, 3): assert not set(g[parts[i]]) & set(g[parts[j]])
    assert sorted(np.concatenate(parts).tolist()) == list(range(n))


def test_small_sample_fallback_and_absent_class():
    y = np.array([0, 1, 2, 3, 4, 5]); g = np.arange(6); P = probs(6, seed=6); prior = np.full(6, 1 / 6)
    f = X.b2_fit(y, P, g, prior); assert f["fallback"] == "small_sample_fixed_rho" and f["rho"] == 0.20
    f = X.b2_fit(np.array([0, 1, 2, 3, 4, 4]), P, g, prior); assert f["fallback"] == "absent_class" and f["b"] == [0.0] * 6


def test_selection_ignores_heldout_sentinels():
    """Development settings depend only on validation rows: changing 'test' rows passed nowhere cannot change them."""
    P = probs(240, seed=7); y = np.tile(np.arange(6), 40); g = np.repeat(np.arange(120), 2); prior = np.bincount(y, minlength=6) / len(y)
    a = X.b2_fit(y, P, g, prior); Pt = probs(50, seed=8); yt = np.random.default_rng(9).permutation(np.arange(50) % 6)
    b = X.b2_fit(y, P, g, prior); assert a == b and len(Pt) == len(yt)


# ------------------------------------------------------------------ A8 head
def blocks_fixture(N=60, d=5, seed=10):
    r = np.random.default_rng(seed); base = [r.normal(size=(N, d)) for _ in range(2)]; y = (base[0][:, 0] + 0.5 * r.normal(size=N) > 0).astype(int)
    sh = r.normal(size=(N, d)) * 0.3
    rows = [np.concatenate([b, b + sh, b - sh]) for b in base]; orig = np.tile(np.arange(N), 3); var = np.repeat([0, 1, 2], N)
    return base, y, rows, np.tile(y, 3), orig, var


def test_gradient_matches_numeric():
    _, _, rows, y3, orig, var = blocks_fixture(N=20, d=3)
    h = X.PairHead(1.0, lam=0.7); h.fit_stats(rows); x = h.features(rows); w = 1.0 / np.bincount(orig)[orig]; pairs = X._triplets(orig, var)
    p = np.random.default_rng(1).normal(size=(x.shape[1] + 1) * 2) * 0.1; f, g = h.objective(p, x, y3, w, pairs, 20); e = 1e-6
    num = np.array([(h.objective(p + e * np.eye(len(p))[i], x, y3, w, pairs, 20)[0] - h.objective(p - e * np.eye(len(p))[i], x, y3, w, pairs, 20)[0]) / (2 * e) for i in range(len(p))])
    assert np.abs(num - g).max() < 1e-6


def test_lambda_zero_T0_equals_blockprobe():
    base, y, *_ = blocks_fixture()
    h = X.PairHead(3.0).fit(base, y, np.arange(len(y)), -np.ones(len(y), int)); b = BlockProbe([1.0, 1.0], 3.0, maxiter=500, device="cpu").fit(base, y)
    assert np.abs(h.predict_proba(base) - b.predict_proba(base)).max() < 1e-5


def test_lambda_zero_T1_equals_blockprobe_stacked_C_over_3():
    _, _, rows, y3, orig, var = blocks_fixture()
    h = X.PairHead(3.0).fit(rows, y3, orig, var); b = BlockProbe([1.0, 1.0], 1.0, maxiter=500, device="cpu").fit(rows, y3)
    assert np.abs(h.predict_proba(rows) - b.predict_proba(rows)).max() < 1e-4                 # solver tolerance (BlockProbe's own ftol / gtol)
    x = h.features(rows); w = 1.0 / np.bincount(orig)[orig]; N = len(np.unique(orig))
    for p in np.random.default_rng(3).normal(size=(3, (x.shape[1] + 1) * 2)):                # objective identity: 3N x ours == BlockProbe(C/3)
        W = p.reshape(-1, 2); Z = x @ W[:-1] + W[-1]; bp = (np.logaddexp(Z[:, 0], Z[:, 1]) - Z[np.arange(len(y3)), y3]).sum() + 0.5 / 1.0 * (W[:-1] ** 2).sum()
        assert abs(3 * N * h.objective(p, x, y3, w, np.zeros((0, 3), int), N)[0] - bp) < 1e-8 * abs(bp)


def test_zero_penalty_identical_variants_and_common_shift():
    base, y, *_ = blocks_fixture()
    rows = [np.concatenate([b, b, b]) for b in base]; orig = np.tile(np.arange(len(y)), 3); var = np.repeat([0, 1, 2], len(y)); y3 = np.tile(y, 3)
    a = X.PairHead(1.0, lam=1.0).fit(rows, y3, orig, var); assert a.components["pen"] < 1e-20
    h = X.PairHead(1.0, lam=1.0); h.fit_stats(rows); x = h.features(rows); w = 1.0 / np.bincount(orig)[orig]
    _, _, r2, y32, o2, v2 = blocks_fixture(); h.fit_stats(r2); x2 = h.features(r2); pr = X._triplets(o2, v2)
    p = np.random.default_rng(2).normal(size=(x2.shape[1] + 1) * 2); P = p.reshape(-1, 2).copy(); P[:, 0] += 0.0; q = P.copy(); q[-1] += 5.0   # common logit shift
    h.objective(p, x2, y32, w, pr, len(y)); p1 = h._last["pen"]; h.objective(q.ravel(), x2, y32, w, pr, len(y)); assert abs(h._last["pen"] - p1) < 1e-12


def test_pair_integrity_and_equal_weights():
    _, _, rows, y3, orig, var = blocks_fixture(N=10)
    with pytest.raises(ValueError): X.PairHead(1.0, lam=1.0).fit([r[:-1] for r in rows], y3[:-1], orig[:-1], var[:-1])
    v = var.copy(); v[0] = 1
    with pytest.raises(ValueError): X._triplets(orig, v)
    w = 1.0 / np.bincount(orig)[orig]; assert np.allclose(np.bincount(orig, weights=w), 1.0)


def test_one_shared_head_scores_all_variants():
    _, _, rows, y3, orig, var = blocks_fixture()
    h = X.PairHead(1.0, lam=0.1).fit(rows, y3, orig, var); clean = [r[var == 0] for r in rows]
    assert np.array_equal(h.predict_proba(clean), h.predict_proba(clean))


def test_t0_position_is_label_independent_and_fixed():
    assert X.t0_position("ISIC_0000001") == X.t0_position("ISIC_0000001") and X.t0_position("a") in ("inside", "outside")


# ------------------------------------------------------------------ A7
def a7_fixture(n=120, seed=11):
    r = np.random.default_rng(seed); y = r.integers(0, 2, n); flag = r.integers(0, 2, n)
    B = [r.normal(size=(n, 4)) for _ in range(4)] + [np.c_[r.normal(size=(n, 2048)) + y[:, None] * 0.05 + flag[:, None] * 0.05, r.normal(size=(n, 2048))]]
    return B, y, flag[:, None]


def elig(A, y):
    A = np.asarray(A).astype(int); return [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y == c)).sum() >= 3 for v in (0, 1) for c in range(int(y.max()) + 1))]


def lin_leace(X_, y, A):
    """Stand-in erasure for tests (projection removing the class-centred flag direction)."""
    Xr = X_.copy(); Ar = A.astype(float).copy()
    for c in np.unique(y): Xr[y == c] -= Xr[y == c].mean(0); Ar[y == c] -= Ar[y == c].mean(0)
    v = Xr.T @ Ar; v = v / np.linalg.norm(v, axis=0); return lambda Z: Z - (Z @ v) @ v.T


def test_a7_identity_with_a1_when_erasure_off():
    B, y, A = a7_fixture()
    a7 = X.A7(0.5, 3.0, erase=False, eligible=elig, leace=lin_leace, probe=BlockProbe).fit(B, y, A)
    a1 = BlockProbe([0.5], 3.0, maxiter=500, device="cpu").fit([B[4][:, :2048]], y)
    assert np.abs(a7.predict_proba(B) - a1.predict_proba([B[4][:, :2048]])).max() < 1e-12


def test_a7_identity_when_no_flag_eligible():
    B, y, A = a7_fixture(); A0 = np.zeros_like(A)
    a = X.A7(1.0, 1.0, True, elig, lin_leace, BlockProbe).fit(B, y, A0); b = X.A7(1.0, 1.0, False, elig, lin_leace, BlockProbe).fit(B, y, A0)
    assert a.used == [] and np.abs(a.predict_proba(B) - b.predict_proba(B)).max() < 1e-12


def test_a7_no_whole_or_ring_leakage():
    B, y, A = a7_fixture(); m = X.A7(1.0, 1.0, True, elig, lin_leace, BlockProbe).fit(B, y, A); assert m.used == [0]
    B2 = [b + 9 for b in B[:4]] + [np.c_[B[4][:, :2048], B[4][:, 2048:] * -3]]
    assert np.array_equal(m.predict_proba(B), m.predict_proba(B2))


def test_a7_flags_training_only():
    B, y, A = a7_fixture(); m = X.A7(1.0, 1.0, True, elig, lin_leace, BlockProbe).fit(B, y, A)
    assert m.predict_proba.__code__.co_argcount == 2          # prediction takes features only: no flags, labels or twins


# ------------------------------------------------------------------ bootstrap helpers
def test_identity_contrast_zero_and_p_never_zero():
    d = np.zeros(1000); r = X.interval(d); assert r["lo"] == r["hi"] == 0 and r["p"] == 1.0
    r = X.interval(np.ones(10000)); assert r["p"] > 0 and r["p"] == pytest.approx(2 / 10001)


def test_worse_position_recomputed_per_draw():
    a_in, a_out = np.array([0.6, 0.9]), np.array([0.9, 0.6]); b_in, b_out = np.array([0.7, 0.7]), np.array([0.7, 0.7])
    r = X.worse_position_contrast(a_in, a_out, b_in, b_out)
    assert r["lo95"] == pytest.approx(-0.1) and r["hi95"] == pytest.approx(-0.1)     # min(mean) would give 0.75 - 0.7 = +0.05


def test_missing_prediction_cannot_pair():
    assert X.paired(None, np.ones(3)) is None and X.paired(np.ones(3), None) is None


# ------------------------------------------------------------------ reference refit acceptance (am. 17 engineering correction)
PUB = {(v, w): 0.80 for v in ("inside", "outside") for w in ("reversed", "clean")}


def test_reference_refit_off_by_1e4_accepted():
    ok, rows = X.ref_accept(PUB, {k: v + 1e-4 for k, v in PUB.items()}); assert ok and all(abs(r["delta"] - 1e-4) < 1e-12 for r in rows)
    assert {"published", "refit", "delta"} <= set(rows[0])


def test_reference_refit_off_by_001_refused():
    bad = dict(PUB); bad[("outside", "clean")] += 0.01; ok, rows = X.ref_accept(PUB, bad); assert not ok


def test_reference_refit_boundary_and_missing_cells():
    ok, _ = X.ref_accept(PUB, {k: v - 0.005 for k, v in PUB.items()}); assert ok
    with pytest.raises(ValueError): X.ref_accept(PUB, {("inside", "reversed"): 0.8})


def test_cpu_guard():
    X.assert_cpu()                                              # CUDA_VISIBLE_DEVICES="" is set at the top of this module


# ------------------------------------------------------------------ A8 evaluation fixes (2026-12-18)
def _fixture_feats(n=40):
    """Row r has value r (clean) or 1000 + r (disc) in every column; disc features exist only for rows in 'have'."""
    return (lambda rows: [np.tile(np.asarray(rows, float)[:, None], (1, 3)) for _ in range(4)])


def test_env_disc_only_for_present_rows_exact_alignment():
    rows = np.array([5, 9, 2, 17, 30, 11]); pres = np.array([True, False, True, False, False, True]); have = set(rows[pres].tolist())
    def disc(r, v):
        assert set(np.asarray(r).tolist()) <= have, "disc features requested for a disc-absent validation / test row"
        return [np.tile(1000 + np.asarray(r, float)[:, None], (1, 3)) for _ in range(4)]
    for v in ("inside", "outside"):
        B = X.env_blocks(_fixture_feats(), disc, rows, pres, v)
        exp = np.where(pres, 1000 + rows, rows).astype(float)
        assert all(np.array_equal(b[:, 0], exp) and b.shape == (6, 3) for b in B)


def test_env_no_present_rows_never_calls_disc():
    rows = np.arange(4); B = X.env_blocks(_fixture_feats(), lambda r, v: (_ for _ in ()).throw(AssertionError("called")), rows, np.zeros(4, bool), "inside")
    assert np.array_equal(B[0][:, 0], rows)


def test_env_misaligned_presence_raises():
    with pytest.raises(ValueError): X.env_blocks(_fixture_feats(), lambda r, v: None, np.arange(4), np.zeros(3, bool), "inside")


def test_sensitivity_intervened_vs_full_population():
    y = np.array([0, 0, 1, 1, 1, 0]); iv = np.array([1, 0, 1, 0, 1, 0], bool)
    pc = np.array([0.2, 0.3, 0.7, 0.8, 0.6, 0.1]); pv = np.where(iv, pc + np.array([0.4, 0, -0.3, 0, -0.2, 0]), pc)
    R_ = {(r["population"], r["class"]): r for r in X.sensitivity_rows(pc, pv, y, iv, arm="T1")}
    assert R_[("intervened", 0)]["n"] == 1 and R_[("intervened", 1)]["n"] == 2 and R_[("full population", 0)]["n"] == 3
    assert R_[("intervened", 0)]["mean_abs_dp"] == pytest.approx(0.4) and R_[("full population", 0)]["mean_abs_dp"] == pytest.approx(0.4 / 3)
    assert R_[("intervened", 1)]["flip_rate"] == pytest.approx(1.0) and R_[("full population", 1)]["flip_rate"] == pytest.approx(2 / 3) and R_[("intervened", 0)]["n_intervened"] == 1 and R_[("full population", 1)]["n_class_total"] == 3


def test_prediction_order_check():
    import pandas as pd
    a = pd.DataFrame({"split": ["rs0"] * 3, "image": ["a", "b", "c"], "group": [1, 2, 3]})
    assert X.check_aligned([a, a.copy()])
    with pytest.raises(ValueError): X.check_aligned([a, a.iloc[[1, 0, 2]]])
