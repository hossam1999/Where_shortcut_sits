"""The two weight steps against hand-worked cases and an independent solver (all vertices of the feasible set)."""
import itertools
import numpy as np, pytest
import cp_core as C
I4 = np.eye(4); on_simplex = lambda w: (w >= 0).all() and w.sum() == pytest.approx(1)


def a_P(l): p = np.exp(l - np.max(l)); p /= p.sum(); return p * np.log(p) - p * (p * np.log(p)).sum()


def vertices(obj, rows, rhs, n):
    """max obj.w, sum w = 1, w >= 0, rows w >= rhs, by enumerating vertices; None if infeasible."""
    A = np.vstack([np.eye(n)] + ([rows] if len(rows) else [])); b = np.r_[np.zeros(n), rhs]; best = None
    for c in itertools.combinations(range(len(A)), n - 1):
        M = np.vstack([np.ones(n), A[list(c)]])
        if abs(np.linalg.det(M)) < 1e-10: continue
        w = np.linalg.solve(M, np.r_[1, b[list(c)]])
        if (A @ w >= b - 1e-9).all() and (best is None or obj @ w > best): best = obj @ w
    return best


def reference(v, l, G):
    """The registered rules, written a second time.  -> (objective, constraint rows, right sides) on scaled G"""
    G = G / np.diag(G).max(); j = int(np.argmax(l))
    if v == "P": a = a_P(l); ga = G @ a; return ga, G, np.array([0 if k == j else ga[k] for k in range(len(l))])
    q = l / l.sum(); u = (q * np.log(4 * q)).sum(); a = np.log(4 * q) - u; ga = G @ a
    if u <= 1e-4: return G.sum(0), np.vstack([G, ga]), np.r_[np.zeros(4), min(0, ga.max())]
    if (ga <= 0).all(): return ga, G, np.zeros(4)
    k = [i for i in range(4) if i == j or ga[i] <= 0]; return ga, G[k], np.array([0 if i == j else ga[i] for i in k])


def test_P_puts_all_weight_on_the_only_hard_group():
    w, e = C.weight_step("P", [3., 0, 0, 0], I4); assert e == "lp" and w == pytest.approx([1, 0, 0, 0])


def test_P_second_hard_group_keeps_exactly_its_lower_bound():
    l = np.log([.4, .35, .2, .05]); a = a_P(l); assert a[1] == pytest.approx(.35 * (np.log(.35) + 1.2056), abs=1e-4) and a[0] > a[1] > 0 > a[2] and 0 > a[3]; w, _ = C.weight_step("P", l, I4); assert w == pytest.approx([1 - a[1], a[1], 0, 0], abs=1e-7)


def test_P_equal_losses_give_uniform_weights():
    w, e = C.weight_step("P", [.7] * 4, 5 * I4); assert e == "balanced" and w == pytest.approx([.25] * 4)


def test_P_small_combined_gradient_gives_uniform_weights():
    w, e = C.weight_step("P", [3., 0, 0, 0], 1e-10 * I4); assert e == "balanced" and w == pytest.approx([.25] * 4)


def test_P_missing_group_gets_zero_and_the_rest_is_solved_without_it():
    G = np.random.default_rng(0).normal(size=(4, 9)); G = G @ G.T; l = np.array([1.2, np.nan, .4, .9]); w, e = C.weight_step("P", l, np.where(np.isnan(l)[:, None] | np.isnan(l), 0, G)); h = [0, 2, 3]
    o, A, b = reference("P", l[h], G[np.ix_(h, h)]); assert w[1] == 0 and on_simplex(w) and o @ w[h] == pytest.approx(vertices(o, A, b, 3), abs=1e-6)


def test_P_programme_without_solution_gives_uniform_weights():
    s = np.array([.1, -2, 0, 0]); l = np.log([.4, .35, .2, .05]); c = s @ a_P(l); assert c < 0          # the hardest group needs s.w >= 0, the second one s.w <= c < 0
    w, e = C.weight_step("P", l, np.outer(s, s)); assert e == "no_solution" and w == pytest.approx([.25] * 4); o, A, b = reference("P", l, np.outer(s, s)); assert vertices(o, A, b, 4) is None


def test_C_near_equal_losses_without_solution_give_uniform_weights():
    """All (Ga)_k < 0, so only group 1 alone reaches max_k (Ga)_k; its gradient conflicts with groups 3 and 4, so (Gw) >= 0 fails."""
    X = np.array([[5, 1.], [5, 2], [-5, 1.5], [-5, 2]]); G = X @ X.T; l = .5 * (1 + .01 * np.array([1, -1, 1, -1.])); o, A, b = reference("C", l, G); assert vertices(o, A, b, 4) is None
    w, e = C.weight_step("C", l, G); assert e == "no_solution" and w == pytest.approx([.25] * 4)


def test_C_unequal_losses_always_have_a_solution():
    """The minimum-norm point of the gradients' convex hull satisfies (Gw) >= 0, and every bound of this branch is <= 0."""
    r = np.random.default_rng(1)
    for _ in range(1500): X = r.normal(size=(4, int(r.integers(1, 5)))); assert C.weight_step("C", r.random(4) + .01, X @ X.T)[1] != "no_solution"


def test_C_unequal_losses_hand_case():
    w, e = C.weight_step("C", [4., 1, 1, 1], I4); assert e == "lp" and w == pytest.approx([1, 0, 0, 0])


def test_C_equal_losses_maximise_the_summed_decrease():
    w, e = C.weight_step("C", [.7] * 4, np.diag([1., 2, 1, 1])); assert e == "balanced" and w == pytest.approx([0, 1, 0, 0])


def test_C_missing_group_gives_uniform_weights():
    w, e = C.weight_step("C", [1., np.nan, 2, 3], I4); assert e == "missing" and w == pytest.approx([.25] * 4)


@pytest.mark.parametrize("v", ["P", "C"])
def test_random_programmes_reach_the_optimum_and_ignore_the_gradient_scale(v):
    r = np.random.default_rng(5); ev = {}
    for i in range(400):
        X = r.normal(size=(4, int(r.integers(1, 7)))); G = X @ X.T; l = r.random(4) * 2 + .01 if i % 4 else .5 + 1e-3 * r.random(4); w, e = C.weight_step(v, l, G); ev[e] = ev.get(e, 0) + 1; assert on_simplex(w); o, A, b = reference(v, l, G)
        if v == "P" and e == "balanced": continue
        best = vertices(o, A, b, 4); assert (best is None) == (e == "no_solution"), (i, e, best)
        if best is not None: assert o @ w == pytest.approx(best, abs=1e-6) and (A @ w >= b - 1e-6).all(); w2, e2 = C.weight_step(v, l, 1e-3 * G); assert (v == "P" and e2 == "balanced") or o @ w2 == pytest.approx(best, abs=1e-5)
    assert ev.get("lp", 0) > 100
