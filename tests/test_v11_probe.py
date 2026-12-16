"""v11 head: equivalence with the author's prototype objective, gradients, standardisation and edge cases (synthetic data only)."""
import sys
from pathlib import Path
import numpy as np, pytest
from scipy.optimize import check_grad
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/replication/v11"))
import probe as P

rng = np.random.default_rng(20261216)
N, K = 90, 3
y = np.arange(N) % K
g = rng.normal(size=(N, 6)); g[np.arange(N), y] += 2
l = rng.normal(size=(N, 9)); l[np.arange(N), y + 3] += 1
q = rng.random(N)


def proto_features(g_, l_, q_, stats, alpha):
    out = []
    for a, (mu, sd) in zip((g_, l_), stats):
        z = (a - mu) / sd; out.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12))
    return np.concatenate([out[0], alpha * q_[:, None] * out[1]], 1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_objective_matches_prototype(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available(): pytest.skip("no GPU")
    x = rng.normal(size=(N, 5)); d = [rng.normal(size=(N, 5)), rng.normal(size=(N, 5))]
    w = rng.normal(size=(6 * K,))
    a = P.objective(w, x, y, K, 0.7, d, 0.5); b = P._TorchObjective(x, y, K, 0.7, d, 0.5, device)(w)
    assert abs(a[0] - b[0]) < 1e-8 * max(1, abs(a[0])); np.testing.assert_allclose(a[1], b[1], rtol=1e-9, atol=1e-9)


def test_gradient_finite_difference():
    x = rng.normal(size=(40, 4)); d = [rng.normal(size=(40, 4))]; yy = np.arange(40) % 3
    err = check_grad(lambda w: P.objective(w, x, yy, 3, 1.0, d, 2.0)[0], lambda w: P.objective(w, x, yy, 3, 1.0, d, 2.0)[1], rng.normal(size=15))
    assert err < 1e-4


def test_fit_matches_prototype_predictions():
    from scipy.optimize import minimize
    from scipy.special import softmax
    m = P.BlockProbe([1.0, 2.0], C=1.0, q_blocks=[1], device="cpu").fit([g, l], y, q)
    stats = [(a.mean(0), np.maximum(a.std(0), 1e-6)) for a in (g, l)]; x = proto_features(g, l, q, stats, 2.0)
    r = minimize(P.objective, np.zeros((x.shape[1] + 1) * K), args=(x, y, K, 1.0), jac=True, method="L-BFGS-B", options=dict(maxiter=500, ftol=1e-10))
    W = r.x.reshape(-1, K); np.testing.assert_allclose(m.predict_proba([g, l], q), softmax(x @ W[:-1] + W[-1], axis=1), atol=1e-6)


def test_training_only_standardisation_and_zero_variance():
    gg = g.copy(); gg[:, 0] = 5.0
    m = P.BlockProbe([1.0], device="cpu").fit([gg], y)
    assert m.stats[0][1][0] == 1e-6 and np.isfinite(m.predict_proba([gg + 0.0])).all()
    shifted = gg + 100.0                                                 # test rows use training statistics, not their own
    assert not np.allclose(m.features([shifted]), m.features([gg]))


def test_q_zero_and_alpha_zero_remove_local_block():
    m = P.BlockProbe([1.0, 1.0], q_blocks=[1], device="cpu").fit([g, l], y, q)
    z = np.zeros(N); np.testing.assert_allclose(m.predict_proba([g, l], z), m.predict_proba([g, l + 50], z))
    m0 = P.BlockProbe([1.0, 0.0], device="cpu").fit([g, l], y)
    np.testing.assert_allclose(m0.predict_proba([g, l]), m0.predict_proba([g, l + 40]))


def test_probabilities_finite_and_normalised():
    p = P.BlockProbe([1.0, 1.0], device="cpu").fit([g, l], y).predict_proba([g, l])
    assert np.isfinite(p).all(); np.testing.assert_allclose(p.sum(1), 1.0)


def test_lambda_zero_and_identical_edits_reproduce_A():
    a = P.BlockProbe([1.0, 1.0], device="cpu").fit([g, l], y)
    c = P.BlockProbe([1.0, 1.0], strength=1.0, device="cpu").fit([g, l], y, None, [([g, l], None), ([g, l], None)])
    np.testing.assert_allclose(a.predict_proba([g, l]), c.predict_proba([g, l]), atol=1e-8)


def test_penalty_reduces_view_disagreement():
    views = [([g, l + 1], None), ([g, l - 1], None)]
    a = P.BlockProbe([1.0, 1.0], device="cpu").fit([g, l], y); c = P.BlockProbe([1.0, 1.0], strength=5.0, device="cpu").fit([g, l], y, None, views)
    cost = lambda m: sum(np.square(m.predict_proba(v[0]) - m.predict_proba([g, l])).sum() for v in views)
    assert cost(c) < cost(a)


def test_invalid_inputs():
    m = P.BlockProbe([1.0, 1.0], q_blocks=[1], device="cpu").fit([g, l], y, q)
    with pytest.raises(ValueError): m.predict_proba([g, l], q + 2)
    with pytest.raises(ValueError): m.predict_proba([g, l[:, :5]])
    with pytest.raises(ValueError): m.predict_proba([g, l[:10]])
    with pytest.raises(ValueError): P.BlockProbe([1.0], device="cpu").fit([g], y + 1)
    with pytest.raises(ValueError): P.BlockProbe([1.0], device="cpu").fit([np.full_like(g, np.nan)], y)


def test_stability():
    a = np.array([[[.8, .1], [.5, .2]], np.zeros((2, 2)), np.ones((2, 2))])
    np.testing.assert_allclose(P.stability(a), [.5, 0, 0])
    with pytest.raises(ValueError): P.stability(a + 1)


def test_deterministic():
    a = P.BlockProbe([1.0, 1.0], device="cpu").fit([g, l], y).weights; b = P.BlockProbe([1.0, 1.0], device="cpu").fit([g, l], y).weights
    np.testing.assert_array_equal(a, b)
