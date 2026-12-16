import sys
from pathlib import Path
import numpy as np, pytest
R = Path(__file__).resolve().parents[1] / "scripts/replication"
sys.path[:0] = [str(R / "v13"), str(R / "v11"), str(R / "v8"), str(R / "v7l_p1")]
import v13 as V
from probe import BlockProbe


def data(n=120, seed=0):
    rng = np.random.default_rng(seed); y = np.arange(n) % 3
    G = rng.normal(size=(n, 6)) + y[:, None] * 0.5; L = rng.normal(size=(n, 5)); Rr = rng.normal(size=(n, 4)) + 3
    valid = rng.random(n) > 0.3; return [G, L, Rr], y, valid


def test_r_stats_from_valid_rows_only_and_invalid_zeroed():
    bl, y, v = data(); m = V.V13Probe([1, 1, .25], 1.0, r_block=2, device="cpu").fit(bl, y, q=v.astype(float))
    mu, sd = m.stats[2]; assert np.allclose(mu, bl[2][v].mean(0)) and np.allclose(sd, bl[2][v].std(0))
    x = m.features(bl, v.astype(float)); assert np.all(x[~v, -4:] == 0) and np.all(np.abs(x[v, -4:]).sum(1) > 0)
    assert np.allclose(np.linalg.norm(x[v, -4:], axis=1), .25)


def test_all_valid_equals_blockprobe():
    bl, y, _ = data(); q = np.ones(len(y))
    a = V.V13Probe([1, 2, .25], 1.0, r_block=2, device="cpu").fit(bl, y, q=q)
    b = BlockProbe([1, 2, .25], 1.0, q_blocks=(2,), device="cpu").fit(bl, y, q=q)
    assert np.allclose(a.predict_proba(bl, q), b.predict_proba(bl, q), atol=1e-8)


def test_no_valid_training_R_is_unevaluable():
    bl, y, _ = data()
    with pytest.raises(ValueError, match="unevaluable"):
        V.V13Probe([1, 1, .25], 1.0, r_block=2, device="cpu").fit(bl, y, q=np.zeros(len(y)))


def test_weights_per_arm():
    assert V.weights("A", 2.0) == [1.0, 2.0, 0.25] and V.weights("G+R", 1.0) == [1.0, 0.25]
    assert V.weights("G+L tuned", 0.5) == [1.0, 0.5] and V.weights("G", 1.0) == [1.0] and V.weights("A-shuffled", 0.25) == [1.0, 0.25, 0.25]
