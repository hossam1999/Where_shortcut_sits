"""A63-P13 unit tests for the BIIGMA-Net re-implementation (scripts/replication/p13_biigma/model.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/replication/p13_biigma"))
from model import rbf_hsic, prune_and_map, vector_sampling, wce, l_indep, Projection  # noqa: E402


def _hsic_numpy(a, b, sigma):
    """Direct evaluation of Eq. 2 for one image: (1/n^2) tr(K1 C K2 C), features mean-normalised over positions."""
    x = a.reshape(a.shape[0], -1).T; y = b.reshape(b.shape[0], -1).T
    x = x - x.mean(0); y = y - y.mean(0)
    n = len(x)
    d1 = ((x[:, None] - x[None]) ** 2).sum(-1); d2 = ((y[:, None] - y[None]) ** 2).sum(-1)
    K1, K2 = np.exp(-d1 / (2 * sigma ** 2)), np.exp(-d2 / (2 * sigma ** 2))
    C = np.eye(n) - 1.0 / n
    return np.trace(K1 @ C @ K2 @ C) / n ** 2


def test_hsic_matches_equation():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(1, 4, 5, 5, generator=g, dtype=torch.float64); b = torch.randn(1, 4, 5, 5, generator=g, dtype=torch.float64)
    ours = float(rbf_hsic(a, b, 2.0))
    ref = _hsic_numpy(a[0].numpy(), b[0].numpy(), 2.0)
    assert ours == pytest.approx(ref, rel=1e-9, abs=1e-12)


def test_hsic_independent_vs_dependent():
    g = torch.Generator().manual_seed(1)
    a = torch.randn(8, 3, 7, 7, generator=g, dtype=torch.float64)
    indep = float(rbf_hsic(a, torch.randn(8, 3, 7, 7, generator=g, dtype=torch.float64), 3.0))
    dep = float(rbf_hsic(a, a * 2 + 0.1, 3.0))
    assert dep > 10 * indep and indep < 0.01


def test_prune_and_map():
    s = torch.zeros(1, 3, 4, 4)
    s[0, 0] = torch.arange(16.).reshape(4, 4)          # high variance -> kept
    s[0, 1] = 5.0                                       # zero variance -> pruned
    s[0, 2] = torch.arange(16.).reshape(4, 4) * 0.01    # low variance -> pruned
    M = prune_and_map(s)
    assert torch.allclose(M[0, 0], torch.sigmoid(s[0, 0]))
    assert M.shape == (1, 1, 4, 4) and float(M.min()) > 0 and float(M.max()) < 1


def test_vector_sampling_keeps_salient_and_uses_batch_background():
    g = torch.Generator().manual_seed(0)
    R = torch.randn(2, 6, 3, 3, generator=g)
    M = torch.zeros(2, 1, 3, 3); M[:, :, 1, 1] = 1.0   # only the centre is salient
    H = vector_sampling(R, M, gen=g)
    assert torch.allclose(H[:, :, 1, 1], R[:, :, 1, 1])
    bg_vectors = ((1 - M) * R).permute(0, 2, 3, 1).reshape(-1, 6)
    for i in range(2):
        for (r, c) in [(0, 0), (2, 2), (0, 2)]:
            v = H[i, :, r, c]
            assert (bg_vectors - v).abs().sum(1).min() < 1e-6   # every background vector comes from the batch's background set


def test_wce_inverse_frequency():
    logits = torch.zeros(4, 3); y = torch.tensor([0, 0, 0, 1])
    w = torch.tensor([1 / 3, 1.0, 1.0])
    expected = (np.log(3) * (3 * (1 / 3) + 1.0)) / 4
    assert float(wce(logits, y, w)) == pytest.approx(expected, rel=1e-6)


def test_l_indep_sums_ordered_pairs_over_k2():
    g = torch.Generator().manual_seed(2)
    heads = [torch.randn(2, 4, 3, 3, generator=g, dtype=torch.float64) for _ in range(3)]
    p = [torch.zeros(5, dtype=torch.float64)]          # zero weights -> no L2 term
    pairs = sum(rbf_hsic(heads[i], heads[j], 1.0) for i in range(3) for j in range(3) if i != j) / 9
    assert float(l_indep(heads, 1.0, p)) == pytest.approx(float(pairs))


def test_projection_shapes():
    P = Projection(32, 32)
    assert P(torch.randn(2, 32, 7, 7)).shape == (2, 32, 7, 7)


def test_toy_background_shortcut():
    """Toy check: a background feature predicts the label in training; the sampling branch's input H (with background vectors
    shuffled across the batch) carries less label information at background positions than R does."""
    g = torch.Generator().manual_seed(3)
    B, C, S = 64, 4, 5
    y = torch.arange(B) % 2
    R = torch.randn(B, C, S, S, generator=g) * 0.1
    R[:, 0, 0, 0] += y.float() * 3.0                     # background shortcut at a corner position
    R[:, 1, 2, 2] += y.float() * 3.0                     # core feature at the (salient) centre
    M = torch.zeros(B, 1, S, S); M[:, :, 2, 2] = 1.0
    H = vector_sampling(R, M, gen=g)
    corr = lambda v: abs(float(np.corrcoef(v.numpy(), y.numpy())[0, 1]))
    assert corr(R[:, 0, 0, 0]) > 0.9 and corr(H[:, 0, 0, 0]) < 0.4
    assert corr(H[:, 1, 2, 2]) > 0.9
