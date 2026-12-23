"""A84, protocol section 6 step 2: every test on made-up data; no real image, feature or label is read."""
import importlib.util
import numpy as np, pytest
import cm


@pytest.fixture(scope="module")
def m(): q = cm.lc.cpu_mods(); q.torch.set_num_threads(4); return q


def made_up(seed=0, n=160, nv=60, nt=40, d=6, blocks=4, labels=2, K=2):
    """A raw split in the a8_raw_splits format with `labels` artifact labels linked to the diagnosis; rows are training, validation, test."""
    r = np.random.default_rng(seed); N = n + nv + nt; y = r.integers(0, K, N); y[:K * 4] = np.tile(np.arange(K), 4); A = (r.random((N, labels)) < np.where(y[:, None] == 1, .7, .3)).astype(int); base = r.normal(size=(N, blocks, d)); base[:, :, 0] += .8 * (y == 1)[:, None]
    for j in range(labels): base[:, :, 1 + j] += 1.2 * A[:, [j]]
    F = {"clean": base, "inside": base + .3 * r.normal(size=base.shape) + .5, "outside": base + .3 * r.normal(size=base.shape) - .4}; g = lambda v, q: [F[v][np.asarray(q, int)][:, j].astype(float) for j in range(blocks)]; pres = r.random(N) < np.where(y == 1, .9, .1); tr, va, te = np.arange(n), np.arange(n, n + nv), np.arange(n + nv, N); nat = np.where(np.arange(N)[:, None] < n, A, 0)
    return dict(split="made-up", tr=tr, va=va, te=te, y=y, ids=np.array([f"i{k}" for k in range(N)]), groups=np.arange(N), nat=nat, clean=lambda q: g("clean", q), disc=lambda q, v: g(v, q), pres_tr=pres[tr], pres_va=pres[va], pres_te=pres[te]), A


def no_test(R): return {**R, "te": np.zeros(0, int), "pres_te": np.zeros(0, bool)}


def bench():
    s = importlib.util.spec_from_file_location("bench", cm.ROOT / "scripts/extensions/multiclass_final/t4_kit/bench.py"); b = importlib.util.module_from_spec(s); s.loader.exec_module(b); return b


# ------------------------------------------------------------------ weights of 1 give T3 and T4 back
@pytest.mark.parametrize("arm", ["T3", "T4"])
def test_weights_of_one_give_t3_and_t4_back(m, arm):
    R, A = made_up(); R = no_test(R); S = m.St.a8_sets("x", raw=[R])[0]; res, rep, get = cm.fit_arm(m, R, arm, A[R["va"]])
    for s in cm.GRID:
        h, tf, v = m.St.fit8(arm, S, s[1], s[0]); P = get(s); assert list(P["used"]) == list(h.used)
        for q in cm.VIEWS: B = R["clean"](R["va"]) if q == "clean" else S["val"][q][0]; assert np.abs(cm.predict(m, P, B) - h.predict_proba(tf(B))).max() < 1e-8
        assert abs(res["plain"][s] - np.mean(list(v.values()))) < 1e-12


def test_v1_without_labels_is_t3_and_v2_without_erasable_labels_uses_the_disc_only(m):
    R, _ = made_up(labels=0); R = no_test(R); z = np.zeros((len(R["va"]), 0), int); a, _, ga = cm.fit_arm(m, R, "V1", z); b, _, gb = cm.fit_arm(m, R, "T3", z); assert a["balanced"] == b["balanced"] and all(np.array_equal(ga(s)["W"], gb(s)["W"]) for s in cm.GRID); assert cm.fit_arm(m, R, "V2", z)[0]["info"]["erased"] == [0]


# ------------------------------------------------------------------ weighted objective
def test_an_original_with_weight_two_equals_the_same_original_twice(m):
    R, _ = made_up(labels=0); X, y, orig, trip, _ = cm.triplets(R); h = m.X.PairHead(1.0).fit_stats(X); x = h.features(X); n = len(R["tr"]); S = [(.1, 1.0), (1.0, 10.0)]; u = np.ones(n); u[:20] = 2; k = u.sum() / n
    twice = np.r_[np.arange(3 * n), trip[:20].ravel()]; o2 = np.r_[orig, np.repeat(np.arange(n, n + 20), 3)]; t2 = np.r_[trip, np.arange(3 * n, 3 * n + 60).reshape(20, 3)]
    r = np.random.default_rng(1).normal(size=(2, (x.shape[1] + 1) * 2)); L, C = np.array([.1, 1.0]), np.array([1.0, 10.0]); a = cm.evaluate(x, y, u[orig] / 3, trip, u, 2, r, C, L); b = cm.evaluate(x[twice], y[twice], np.full(len(twice), 1 / 3), t2, np.ones(n + 20), 2, r, C, L); assert np.allclose(a[0], b[0], rtol=1e-12) and np.allclose(a[1], b[1], atol=1e-10)
    A = cm.fit_grid(m, x, y, orig, trip, u / k, [(l, c * k) for l, c in S]); B = cm.fit_grid(m, x[twice], y[twice], o2, t2, np.ones(n + 20), S)               # weights with mean 1: C scales with the mean weight
    for (l, c) in S: assert np.abs(x @ A[(l, c * k)]["W"][:-1] - x @ B[(l, c)]["W"][:-1]).max() < 1e-3


def test_gradient_of_the_weighted_objective():
    r = np.random.default_rng(0); n, d = 12, 5
    for K in (2, 9):
        x = r.normal(size=(3 * n, d)); y = np.tile(np.r_[np.arange(K), r.integers(0, K, 20)][:n], 3); trip = np.arange(3 * n).reshape(3, n).T; u = r.random(n) * 2; rw = np.tile(u, 3) / 3; P = r.normal(size=(3, (d + 1) * K)); C, L = np.array([.3, 3, 30.0]), np.array([.01, .1, 1.0]); v, g = cm.evaluate(x, y, rw, trip, u, K, P, C, L)
        for j in range(P.shape[1]): E = np.zeros_like(P); E[:, j] = 1e-6; num = (cm.evaluate(x, y, rw, trip, u, K, P + E, C, L)[0] - cm.evaluate(x, y, rw, trip, u, K, P - E, C, L)[0]) / 2e-6; assert np.allclose(num, g[:, j], atol=1e-5)


def test_objective_equals_pairhead_and_the_nine_class_kit(m):
    r = np.random.default_rng(3); n, d = 30, 7; trip = np.arange(3 * n).reshape(3, n).T; x = r.normal(size=(3 * n, d)); w = np.full(3 * n, 1 / 3); b = bench()
    y = np.tile(r.integers(0, 2, n), 3); p = r.normal(size=(d + 1) * 2); v, g = cm.evaluate(x, y, w, trip, np.ones(n), 2, p[None], np.array([3.0]), np.array([.1])); h = m.X.PairHead(3.0, .1); v2, g2 = h.objective(p, x, y, w, trip, n); assert np.isclose(v[0], v2 * n, rtol=1e-12) and np.allclose(g[0], g2 * n, atol=1e-11)
    good = r.random(n) < .8; orig, w9, pairs = b.prepare(np.arange(n) % 9, good); x = r.normal(size=(len(orig), d)); y = (np.arange(n) % 9)[orig]; p = r.normal(size=(d + 1) * 9); v, g = cm.evaluate(x, y, w9, pairs, np.ones(len(pairs)), 9, p[None], np.array([3.0]), np.array([.1])); v2, g2 = b.objective(p, x, y, w9, pairs, n, 9, 3.0, .1); assert np.isclose(v[0], v2, rtol=1e-12) and np.allclose(g[0], g2, atol=1e-11)
    F = cm.fit_grid(m, x, y, orig, pairs, np.ones(n), [(.1, 3.0), (.01, .3)], K=9); W, _ = b.fit(x, y, w9, pairs, n, 9, 3.0, .1); assert np.abs(b.predict(x, W) - b.predict(x, F[(.1, 3.0)]["W"])).max() < 1e-6


def test_settings_fitted_together_equal_settings_fitted_alone(m):
    R, _ = made_up(labels=0); X, y, orig, trip, _ = cm.triplets(R); x = m.X.PairHead(1.0).fit_stats(X).features(X); u = np.random.default_rng(0).random(len(R["tr"])) + .2; u /= u.mean(); A = cm.fit_grid(m, x, y, orig, trip, u, list(cm.GRID))
    for s in cm.GRID: assert np.abs(x @ (A[s]["W"] - cm.fit_grid(m, x, y, orig, trip, u, [s])[s]["W"])[:-1]).max() < 1e-6


def test_the_retry_and_a_failed_fit_are_reported(m):
    R, _ = made_up(labels=0); X, y, orig, trip, _ = cm.triplets(R); x = m.X.PairHead(1.0).fit_stats(X).features(X); u = np.ones(len(R["tr"])); r = cm.fit_grid(m, x, y, orig, trip, u, [(.01, 30.0)], maxiter=2)[(.01, 30.0)]; assert r["message"].startswith("retry") and not r["converged"] and "not converged" in m.X.material_failure(cm.head(m, [], r))


# ------------------------------------------------------------------ raking
def test_raking_reaches_its_targets_and_equals_a83(m):
    r = np.random.default_rng(0); y = (r.random(3000) < .3).astype(int); A = np.c_[r.random(3000) < np.where(y == 1, .6, .2), r.random(3000) < np.where(y == 1, .3, .5), np.zeros(3000)].astype(int); w, i = cm.rake_labels(m, A, y); w2, j = cm.fc.rw_all(m, A, y); assert np.array_equal(w, w2) and i == j and i["artifacts"] == [0, 1]
    for c in (0, 1):
        assert np.isclose(w[y == c].mean(), 1)
        for q in (0, 1): assert abs(np.average(A[y == c, q], weights=w[y == c]) - A[:, q].mean()) < 1e-5
    y9 = r.integers(0, 9, 5000); A9 = (r.random((5000, 2)) < (.1 + .08 * y9)[:, None]).astype(int); w, i = cm.rake_labels(m, A9, y9); assert all(np.isclose(w[y9 == c].mean(), 1) and abs(np.average(A9[y9 == c, q], weights=w[y9 == c]) - A9[:, q].mean()) < 1e-5 for c in range(9) for q in (0, 1)) and w.max() <= 20 + 1e-9
    assert (cm.rake_labels(m, np.zeros((50, 0), int), y[:50])[0] == 1).all() and (cm.rake_labels(m, np.zeros((50, 2), int), y[:50])[0] == 1).all()


# ------------------------------------------------------------------ selection
def test_balanced_score_is_the_plain_mean_without_labels(m):
    r = np.random.default_rng(0); y = r.integers(0, 2, 200); S = {v: r.normal(size=200) + y for v in cm.VIEWS}; w, _ = cm.rake_labels(m, np.zeros((200, 0), int), y); assert np.isclose(cm.balanced(y, S, w)[0], np.mean([cm.auc(y, s) for s in S.values()]))


def test_test_labels_are_never_read(m):
    R, A = made_up(); va = A[R["va"]]; T = {**R, "y": R["y"].copy()}; T["y"][R["te"]] = np.random.default_rng(5).permutation(R["y"][R["te"]]); a, b = (cm.fit_arm(m, no_test(q), "V2", va)[0] for q in (R, T)); assert a == b and cm.choose(m, a["balanced"], a["fails"]) == cm.choose(m, b["balanced"], b["fails"])
    U = {**R, "y": R["y"].copy()}; U["y"][R["te"]] = -1; assert cm.fit_arm(m, no_test(U), "V2", va)[0] == a
    with pytest.raises(AssertionError): cm.fit_arm(m, R, "V2", va)


def test_rule_for_settings_and_for_the_one_version(m):
    c = cm.choose(m, {(.1, 1.0): .9, (.01, 3.0): .9, (.01, 1.0): .9, (1.0, .3): .8}, {}); assert (c["lambda"], c["C"]) == (.01, 1.0); assert cm.choose(m, {(.1, 1.0): .9, (.01, 3.0): .8, (1.0, 1.0): .7}, {(.1, 1.0): "x"})["C"] == 3.0; assert cm.choose(m, {(.1, 1.0): .9, (.01, 3.0): .8}, {(.1, 1.0): "x", (.01, 3.0): "x"})["C"] is None
    t = lambda a, b, c: cm.choose_version({v: dict.fromkeys(cm.SETS, q) for v, q in zip(cm.VERSIONS, (a, b, c))})[0]; assert t(.900, .901, .9015) == "V1" and t(.900, .9025, .904) == "V2" and t(.900, .901, .904) == "V3" and t(.900, .903, .902) == "V2" and t(.91, .9, .9) == "V1" and t(.898, .9, .8) == "V1"


def test_crop_blocks_and_packed_classifiers(m, tmp_path):
    R, A = made_up(); R = no_test(R); Z = {v: np.random.default_rng(i).normal(size=(len(R["ids"]), 2048)).astype(np.float16) for i, v in enumerate(cm.VIEWS)}; pos = {i: k for k, i in enumerate(R["ids"])}; Q = cm.with_crop(R, lambda v, ids: Z[v][[pos[i] for i in ids]]); assert len(Q["clean"](R["va"])) == 6 and np.array_equal(Q["disc"]([3], "inside")[5][0], Z["inside"][3, 1024:].astype(float))
    pad = lambda f: (lambda *a: [np.c_[b, np.zeros((len(b), 1018))] for b in f(*a)]); Q = cm.with_crop({**R, "clean": pad(R["clean"]), "disc": pad(R["disc"])}, lambda v, ids: Z[v][[pos[i] for i in ids]]); _, rep, get = cm.fit_arm(m, Q, "V3", A[R["va"]], [(.1, 1.0)]); np.savez(tmp_path / "h.npz", **get((.1, 1.0))); P = dict(np.load(tmp_path / "h.npz")); p = cm.predict(m, P, Q["clean"](R["va"])); assert P["mu_std"].shape == (6, 1024) and np.allclose(p.sum(1), 1)
    w, _ = cm.rake_labels(m, A[R["va"]], R["y"][R["va"]]); assert np.isclose(cm.auc(R["y"][R["va"]], p[:, 1], w), rep["0.1|1.0"]["balanced_by_version"]["clean"], atol=1e-9)
