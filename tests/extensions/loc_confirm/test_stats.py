"""Protocol section 6: I = 0 for identical classifiers, signs, bootstrap, verdict and wording.  Synthetic data only."""
import numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score
import lc, lc_report


def cohort(n=600, seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < 0.3).astype(int); g = np.array([f"p{i // 2}" for i in range(n)]); fold = (np.arange(n) // 2) % 5; return r, y, g, fold


def table(shift, seed=0, n=600):
    """shift {(classifier, version): class separation}."""
    r, y, g, f = cohort(n, seed); z = r.normal(size=n); L = []
    for (c, v), s in shift.items(): p = 1 / (1 + np.exp(-(z + s * y))); L.append(pd.DataFrame({"fold": f, "classifier": c, "version": v, "image": [f"i{j}" for j in range(n)], "group": g, "label": y, "p0": 1 - p, "p1": p}))
    return pd.concat(L)


def shifts(ai=(2, -1), ao=(2, 2), t4=(1.8, 1.7)):
    s = {}
    for c, (o, i) in (("A1-in", ai), ("A1-out", ao), ("T4", t4), ("T0", t4)): s.update({(c, "outside"): o, (c, "inside"): i, (c, "clean"): 2})
    s[("A1-in", "neutral_inside")] = 0.5; s[("A1-in", "neutral_outside")] = 2; return s


def q(R, name): return next(r for r in R["rows"] if r["quantity"].startswith(name))


def test_identical_classifiers_give_exactly_zero(m):
    R = lc_report.tables(m.boot, table(shifts(ai=(2, -1), ao=(2, -1))), n=500, min_valid=490); h = q(R, "H1"); assert h["estimate"] == h["lo975"] == h["hi975"] == 0 and h["verdict"] == "fail" and q(R, "H2")["verdict"].startswith("not tested")


def test_signs_and_values_on_a_made_up_example(m):
    T = table(shifts()); R = lc_report.tables(m.boot, T, n=500, min_valid=490)
    def au(c, v): g = T[(T.classifier == c) & (T.version == v)]; return np.mean([roc_auc_score(h.label, h.p1) for _, h in g.groupby("fold")])
    li, lo = au("A1-in", "outside") - au("A1-in", "inside"), au("A1-out", "outside") - au("A1-out", "inside"); assert li > 0.3 and abs(lo) < 1e-12
    assert np.isclose(q(R, "loss A1-in")["estimate"], li, atol=1e-12) and np.isclose(q(R, "H1")["estimate"], li - lo, atol=1e-12) and q(R, "H1")["verdict"] == "pass" and q(R, "H1")["label"] == q(R, "H2")["label"] == "pre-registered"
    S = lc_report.tables(m.boot, table(shifts(ai=(2, 2), ao=(2, -1))), n=500, min_valid=490); assert q(S, "H1")["estimate"] < -0.3 and S["h1"] == "fail" and q(S, "H2")["label"] == "*"
    assert {r["label"] for r in R["rows"] if not r["quantity"].startswith("H")} == {"*"}


def test_bootstrap_resamples_whole_patients_within_folds(m):
    """FoldBoot equals an explicit resample of patients (same generator calls), scored with scikit-learn."""
    r, y, g, f = cohort(200); p = r.random(200); folds = [(y[f == k], g[f == k]) for k in range(5)]; P = [np.c_[1 - p[f == k], p[f == k]] for k in range(5)]; d = m.boot.FoldBoot(folds, B=20, seed=lc.SEED).dist(P)["auroc"]
    rg = np.random.default_rng(lc.SEED); A = np.zeros((20, 5))
    for k, (yy, gg) in enumerate(folds):
        u = np.unique(gg); D = rg.integers(0, len(u), (20, len(u)))
        for b in range(20): i = np.concatenate([np.flatnonzero(gg == u[j]) for j in D[b]]); A[b, k] = roc_auc_score(yy[i], P[k][i, 1])
    assert np.allclose(d, A.mean(1), atol=1e-12)


def test_single_class_draws_are_undefined_and_too_few_give_no_verdict(m):
    y = np.r_[1, np.zeros(9, int)]; g = np.arange(10).astype(str); P = [np.c_[1 - np.linspace(0, 1, 10), np.linspace(0, 1, 10)]] * 5; keys = [(c, v) for c in lc.CLF for v in ("outside", "inside", "clean")]
    R = lc.analyse(m.boot, {k: P for k in keys}, [(y, g)] * 5, 400); d = R["contrast_draws"]["I"]; bad = ~np.isfinite(d); assert 0 < bad.sum() < 400 and (~np.isfinite(R["draws"][("bacc", "A1-in", "clean")]) == bad).all()
    v = np.r_[np.full(101, np.nan), np.ones(9899)]; assert lc.verdict(v)["verdict"] == "no verdict" and lc.verdict(np.r_[np.full(100, np.nan), np.ones(9900)])["verdict"] == "pass"


def test_family_level_is_97_5_percent():
    d = np.arange(10000.0); lo, hi, n = lc.interval(d, lc.LEVEL_FAMILY); assert (lo, hi) == (np.percentile(d, 1.25), np.percentile(d, 98.75)) and lc.K_FAMILY == 2 and n == 10000
    z = np.linspace(-0.02, 1, 10000); assert lc.verdict(z)["verdict"] == "fail" and np.percentile(z, 2.5) > 0           # 95 % would pass, 97.5 % does not


def test_uninformative_flag(m):
    s = shifts(); s[("A1-out", "clean")] = 0; assert lc_report.tables(m.boot, table(s), n=500, min_valid=490)["uninformative"] == ["A1-out"]


def test_registered_wording():
    w = lc.overall_wording; assert w({"HIBA": "pass", "MSKCC": "pass"}) == "the interaction was confirmed in two further cohorts" and w({"HIBA": "fail", "MSKCC": "no verdict"}) == "not confirmed"
    assert w({"HIBA": "insufficient support", "MSKCC": "pass"}) == "confirmed in one of two (confirmed: MSKCC; not confirmed: HIBA)"


def test_misaligned_predictions_are_refused(m):
    T = table(shifts()); i = np.flatnonzero((T.classifier == "T4") & (T.version == "inside") & (T.fold == 0))[:2]; a = T.image.to_numpy(copy=True); a[i] = a[i[::-1]]; T["image"] = a
    with pytest.raises(AssertionError, match="test rows differ"): lc_report.tables(m.boot, T, n=50, min_valid=1)
