import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import numpy as np, pytest
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "scripts/replication/extensions/panderm_loc")]
import pl, lc
have = pytest.mark.skipif(not (lc.PRIV / "HIBA/predictions.csv.gz").exists(), reason="A74's private files are not here")


@pytest.fixture(scope="session")
def m(): return lc.cpu_mods()


def tagged(d):
    """Features that name their row and version: X[v][i] = (i, version code)."""
    return {v: np.c_[np.arange(len(d)), np.full(len(d), j)].astype(np.float32) for j, v in enumerate(("clean", "inside", "outside"))}
