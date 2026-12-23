"""A80 Part 3: thresholds, measures, curves, calibration; committed values against the earlier reports."""
import numpy as np, pandas as pd, pytest
import fo, fo_binary as B


def test_threshold_maximises_balanced_accuracy():
    r = np.random.default_rng(0)
    for _ in range(20):
        y = r.integers(0, 2, 60); s = np.round(r.random(60) + .3 * y, 2); t, b = B.best_threshold(y, s); f = lambda t: ((s > t)[y == 1].mean() + (~(s > t))[y == 0].mean()) / 2; assert np.isclose(f(t), b) and b >= max(f(x) for x in np.linspace(-.1, 1.5, 400)) - 1e-12


def test_threshold_ties_go_closest_to_half(): assert B.best_threshold([0, 0, 1, 1], [.1, .2, .9, .95])[0] == pytest.approx(.55) and B.best_threshold([0, 1], [-3., 1.], c=0.)[0] == -1


def test_ratios_match_sklearn_and_undefined_is_nan():
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
    r = np.random.default_rng(1); y = r.integers(0, 2, 200); h = r.integers(0, 2, 200); q = B.ratios(*(np.array([float(x)]) for x in (((h == 1) & (y == 1)).sum(), ((h == 0) & (y == 1)).sum(), ((h == 0) & (y == 0)).sum(), ((h == 1) & (y == 0)).sum())))
    assert np.isclose(q["accuracy"], accuracy_score(y, h)) and np.isclose(q["balanced_accuracy"], balanced_accuracy_score(y, h)) and np.isclose(q["ppv"], precision_score(y, h)) and np.isclose(q["npv"], precision_score(1 - y, 1 - h)) and np.isclose(q["sensitivity"], recall_score(y, h)) and np.isclose(q["specificity"], recall_score(1 - y, 1 - h)); z = B.ratios(*(np.array([float(x)]) for x in (0, 5, 5, 0))); assert np.isnan(z["ppv"]) and z["npv"] == .5


def test_curves_have_at_most_200_points_and_the_right_area():
    from sklearn.metrics import average_precision_score, roc_auc_score
    r = np.random.default_rng(2); y = r.integers(0, 2, 3000); s = r.normal(size=3000) + y; x, t = B.curve(y, s, "roc"); assert len(x) <= 200 and abs(np.trapezoid(t, x) - roc_auc_score(y, s)) < .002; x, p = B.curve(y, s, "pr"); assert len(x) <= 200 and abs(p.mean() - average_precision_score(y, s)) < .01 and np.isclose(p[-1], y[s >= s[y == 1].min()].mean())


def test_calibration_error():
    y = np.r_[np.zeros(50), np.ones(50)]; e, t = B.ece(y, y.copy()); assert e == 0 and len(t) == 10 and sum(q["images"] for q in t) == 100; assert B.ece(y, np.full(100, .7) + np.arange(100) * 1e-9)[0] == pytest.approx(.5, abs=.3)


@pytest.mark.skipif(not (B.BIN / "measures.csv").exists(), reason="not written yet")
def test_balanced_accuracy_at_half_equals_the_a74_report():
    m = pd.read_csv(B.BIN / "measures.csv"); r = pd.read_csv(fo.ROOT / "results/extensions/loc_confirm_20261222/results.csv"); n = 0; inv = {"disc outside": "outside", "disc inside": "inside", "unmodified": "clean"}
    for a, b in (("balanced_accuracy", "bacc"), ("sensitivity", "sensitivity"), ("specificity", "specificity")):
        for q in m[m.set.str.startswith("A74") & (m.threshold == "0.5") & (m.measure == a)].itertuples():
            w = r[(r.dataset == q.set[4:]) & (r.quantity == b) & (r.classifier == q.model) & (r.version == inv[q.test_condition])].iloc[0]; assert abs(w.estimate - q.estimate) < 1e-9 and abs(w.lo95 - q.lo95) < 1e-4 and abs(w.hi95 - q.hi95) < 1e-4; n += 1
    assert n == 72


@pytest.mark.skipif(not (B.BIN / "measures.csv").exists(), reason="not written yet")
def test_committed_measures_are_complete():
    m = pd.read_csv(B.BIN / "measures.csv", keep_default_na=True); assert set(m.set) == set(B.SETS) and (m.label == "*").all() and (m.groupby(["set", "model", "train_condition", "test_condition"]).size() == 12).all(); c = pd.read_csv(B.BIN / "curves.csv.gz"); assert c.y.between(0, 1).all()
