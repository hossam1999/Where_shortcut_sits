import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/replication/extensions/loc_confirm"))
import lc


@pytest.fixture(scope="session")
def m(): return lc.cpu_mods()


def synth(m, n=500, d=8, seed=0, effect_in=3.0, effect_out=0.0):
    """Synthetic cohort through the real folds, assignment and set builders.  The disc adds a fixed vector to the features: effect_in /
    effect_out for the masked view (outside = 0: the mask removes it), 3 for the whole image at both positions."""
    r = np.random.default_rng(seed); y = (r.random(n) < 0.35).astype(int); g = np.array([f"p{r.integers(0, n // 2)}" for _ in range(n)]); ids = np.array([f"img{i:04d}" for i in range(n)])
    from wtss.synthetic import presence_vector
    t = pd.DataFrame({"image": ids, "group": g, "y": y, "fold": lc.make_folds(y, g), "feasible": True, "pres_corr": presence_vector(ids, y, 0, "train_corr"), "pres_rev": presence_vector(ids, y, 0, "test_rev")})
    s = r.normal(size=(4, d)) ; base = r.normal(size=(n, 4, d)); base[:, 0, 0] += 1.2 * y; W = {"clean": base, "inside": base + 3 * s, "outside": base - 3 * s}
    u = r.normal(size=d); mb = r.normal(size=(n, d)); mb[:, 0] += 1.2 * y; M = {"clean": mb, "inside": mb + effect_in * u, "outside": mb + effect_out * u, "neutral_inside": mb + 0.5 * u, "neutral_outside": mb}
    return lc.Feats(W, M, t)


@pytest.fixture(scope="session")
def F(m): return synth(m)
