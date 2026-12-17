"""A73 amendment 6: the Step 3 verdict rule is the Bonferroni-adjusted percentile interval (2.5/k, 100 - 2.5/k) above 0; Holm p is
reported beside and never decides.  Includes a case where Holm and Bonferroni disagree."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

FINAL = Path(__file__).resolve().parents[1] / "scripts/replication/final"
sys.path.insert(0, str(FINAL))
vfpd = pytest.importorskip("vfpd")


def _row(draws, family="primary", gate=True):
    return {"draws": np.asarray(draws, float), "family": family, "gate_passed": gate}


def _shifted(n_le0, n=10000):
    """n draws with exactly n_le0 at or below 0 (the rest positive), spread so percentiles are well defined."""
    neg = -np.linspace(0.001, 0.01, n_le0) if n_le0 else np.array([])
    return np.concatenate([neg, np.linspace(0.02, 0.2, n - n_le0)])


def test_holm_values():
    np.testing.assert_allclose(vfpd.s3._holm(np.array([0.01, 0.02, 0.03, 0.04])), [0.04, 0.06, 0.06, 0.06])


def test_holm_and_bonferroni_differ():
    # four primary rows; raw p = 2 x (n_le0 / 10000).  Row 3: 70 draws <= 0 -> p 0.014.  Holm (sorted 3rd of 4, multiplier 2)
    # gives 0.028 < 0.05, but its 0.625th percentile (k = 4) is still <= 0, so the Bonferroni interval rule says "not beaten".
    R = pd.DataFrame([_row(_shifted(0)), _row(_shifted(1)), _row(_shifted(70)), _row(_shifted(2))])
    out = vfpd.finalize(R)
    assert out.k_bonferroni.iloc[0] == 4
    assert out.p_holm.iloc[2] < 0.05                         # Holm would call it
    assert out.lo_bonferroni_adj.iloc[2] <= 0                # Bonferroni-adjusted interval does not
    assert out.verdict.iloc[2] == "not beaten"
    assert list(out.verdict.iloc[[0, 1, 3]]) == ["beaten", "beaten", "beaten"]


def test_p_text_and_tail_counts():
    out = vfpd.finalize(pd.DataFrame([_row(_shifted(0)), _row(_shifted(5))]))
    assert out.p_text.iloc[0] == "< 1e-4" and out.n_draws_le0.iloc[0] == 0
    assert out.n_draws_le0.iloc[1] == 5 and out.p.iloc[1] == pytest.approx(0.001)


def test_nonfinite_draws_excluded_and_counted():
    d = _shifted(0, 1000); d[:10] = np.nan
    out = vfpd.finalize(pd.DataFrame([_row(d)]))
    assert out.n_draws_usable.iloc[0] == 990


def test_failed_gate_and_reported_rows_get_no_verdict():
    R = pd.DataFrame([_row(_shifted(0)), _row(_shifted(0), gate=False), _row(_shifted(0), family="reported")])
    out = vfpd.finalize(R)
    assert out.k_bonferroni.iloc[0] == 1
    assert list(out.verdict) == ["beaten", "gate not reproduced (descriptive)", "reported"]
