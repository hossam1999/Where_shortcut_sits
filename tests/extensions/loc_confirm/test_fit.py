"""Protocol section 6: selection ignores test data, grid-failure rule, refit equality, prediction tables.  Synthetic data only."""
import copy, json
import numpy as np, pandas as pd, pytest
import lc, lc_fit, lc_score
from conftest import synth


def picks(m, F, k): c, _ = lc_fit.select_fold(m, F, k); return {a: (x.get("alpha"), x.get("lambda"), x["C"], x["weights_sha1"]) for a, x in c.items()}, c


@pytest.fixture(scope="module")
def small(m): return synth(m, n=260, d=5, seed=3)


def test_shuffled_or_destroyed_test_data_change_no_choice(m, small):
    k = 1; ref, _ = picks(m, small, k); te = lc.split_rows(small.fold, k)["test"]; G = copy.deepcopy(small); G.y[te] = np.random.default_rng(0).permutation(G.y[te])
    for v in ("clean",) + lc.POS: G.W[v][te] = np.nan; G.M[v][te] = np.nan
    assert picks(m, G, k)[0] == ref


def test_validation_data_do_change_the_scores(m, small):
    """The control of the test above: the selection does react to validation labels."""
    va = lc.split_rows(small.fold, 1)["val"]; G = copy.deepcopy(small); G.y[va] = 1 - G.y[va]; a, _ = lc.select_a1(m, small, 1, "inside"); b, _ = lc.select_a1(m, G, 1, "inside"); assert a["val_auroc"] != b["val_auroc"]


def test_a1_is_ablate_arm_on_the_masked_view_only(m, small):
    h = lc.fit_a1(m, small, 0, "inside", 0.5, 1.0); assert isinstance(h, m.A.Arm) and (h.w, h.l, h.e) == (False, "masked", False) and h.used == [] and h.f is None
    big = np.zeros((3, 4096)); big[:, 2048:] = 9; assert h._sel([None] * 4 + [big])[0].shape == (3, 2048) and not h._sel([None] * 4 + [big])[0].any()


def test_failed_settings_are_never_chosen_and_the_guard_stops_the_arm(m, small, monkeypatch):
    ref, _ = lc.select_a1(m, small, 0, "inside"); best = (ref["alpha"], ref["C"]); real = m.X.material_failure
    monkeypatch.setattr(m.X, "material_failure", lambda h: "forced" if (getattr(h, "alpha", None), h.C) == best else real(h)); c, _ = lc.select_a1(m, small, 0, "inside")
    assert (c["alpha"], c["C"]) != best and c["n_failed_candidates"] == 1 and c["status"] == "ok"
    monkeypatch.setattr(m.X, "material_failure", lambda h: "forced" if h.C >= 3 else None); c, _ = lc.select_a1(m, small, 0, "inside"); assert c["C"] is None and c["guard_fired"]


def test_ties_take_the_smaller_alpha_then_the_smaller_c(m, small, monkeypatch):
    monkeypatch.setattr(m.VF, "score", lambda *a: 0.7); c, _ = lc.select_a1(m, small, 0, "outside"); assert (c["alpha"], c["C"]) == (0.5, 0.3)


def test_refit_equals_selection_and_predictions_are_aligned(m, small):
    _, ch = picks(m, small, 2); H = lc_score.fit_fold(m, small, 2, ch); P = lc_score.predict_fold(m, small, 2, H); te = lc.split_rows(small.fold, 2)["test"]
    assert set(map(tuple, P[["classifier", "version"]].drop_duplicates().to_numpy())) == {(c, v) for c in lc.CLF for v in ("outside", "inside", "clean")} | {("A1-in", "neutral_inside"), ("A1-in", "neutral_outside")}
    for _, g in P.groupby(["classifier", "version"]): assert (g.image.to_numpy() == small.ids[te]).all() and (g.label.to_numpy() == small.y[te]).all()
    a = P[P.classifier == "A1-in"].set_index("image"); q = a[a.marked == False]; assert (q[q.version == "inside"].p1 == q[q.version == "clean"].p1).all()       # unmarked images are identical in every version
    bad = json.loads(json.dumps(ch)); bad["T4"]["weights_sha1"] = "0"
    with pytest.raises(AssertionError, match="refit differs"): lc_score.fit_fold(m, small, 2, bad)


def test_the_marker_allows_one_start(tmp_path):
    lc_score.start("HIBA", tmp_path)
    with pytest.raises(SystemExit, match="refusing"): lc_score.start("HIBA", tmp_path)
