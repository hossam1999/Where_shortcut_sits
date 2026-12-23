"""A80 Part 2: nine-class measures, bootstrap, frozen settings, acceptance rule."""
import json
import numpy as np, pandas as pd, pytest
import fo, fo_bcn as N


def toy(n=400, seed=0): r = np.random.default_rng(seed); y = r.integers(0, 9, n); return y, np.where(r.random(n) < .6, y, r.integers(0, 9, n))


def test_measures_match_sklearn():
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
    y, p = toy(); m = {k: v[0] for k, v in N.from_counts(N.counts(y, p, np.ones((1, len(y))))).items()}; assert np.isclose(m["accuracy"], accuracy_score(y, p)) and np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, p)) and np.isclose(m["weighted_f1"], f1_score(y, p, average="weighted")) and np.isclose(m["macro_f1"], f1_score(y, p, average="macro"))
    assert np.allclose([m[f"recall_{k}"] for k in range(9)], recall_score(y, p, average=None)) and np.allclose([m[f"precision_{k}"] for k in range(9)], precision_score(y, p, average=None))


def test_weights_equal_repeated_rows(): y, p = toy(); w = np.random.default_rng(1).integers(0, 4, len(y)); a, b = N.counts(y, p, w[None].astype(float)), N.counts(np.repeat(y, w), np.repeat(p, w), np.ones((1, w.sum()))); assert (a == b).all()


def test_a_class_never_predicted_has_no_precision(): y, p = toy(); p = np.where(p == 7, 0, p); m = N.from_counts(N.counts(y, p, np.ones((1, len(y))))); assert np.isnan(m["precision_7"][0]) and m["recall_7"][0] == 0 and N.nmean([m["precision_7"], np.array([.5])])[0] == .5


def test_committed_r0_scores_give_the_committed_metrics():
    e = pd.read_csv(fo.ROOT / "results/v7l_p1/e1_scores.csv.gz"); e = e[e.arm == "R0"]; p = json.load(open(N.P1)); W = []
    for s in N.SPLITS: q = e[e.split == s]; m = N.from_counts(N.counts(q.label.to_numpy(), q[[f"p{k}" for k in range(9)]].to_numpy().argmax(1), np.ones((1, len(q))))); assert abs(m["weighted_f1"][0] - N.committed()["R0"][s]) < 1e-9; W.append(m)
    a, b = p["released"]["points"]["R0"], p["lesion_disjoint"]["points"]["R0"]; g = lambda k: np.mean([w[k][0] for w in W[1:]]); assert abs(W[0]["macro_f1"][0] - a["macro_f1"]) < 1e-9 and abs(g("macro_f1") - b["macro_f1"]) < 1e-9 and abs(g("balanced_accuracy") - b["bacc"]) < 1e-9 and round(W[0]["accuracy"][0], 3) == .772 and round(g("accuracy"), 3) == .664


def test_bootstrap_matches_the_earlier_block():
    """Same draws as t4z._block: its weighted F1 intervals follow from the same seed."""
    import sys; sys.path.insert(0, str(fo.EXT.parent / "v7l_p1")); import boot; D = []
    for s in range(3): y, p = toy(200, s); D.append({"y": y, "lesion": np.random.default_rng(s).integers(0, 90, 200), "a": p})
    pt, T = N.bootstrap(D, ["a"], True, seed=5, n=300); rng = np.random.default_rng(5); pick = rng.integers(0, 3, (300, 3)); x = np.zeros(300)
    for j in range(3):
        for k in range(3): r = np.flatnonzero(pick[:, j] == k); w = boot.lesion_weights(D[k]["lesion"], len(r), rng); x[r] += boot.metrics_w(D[k]["y"], np.eye(9)[D[k]["a"]], w, which=("wf1",))["wf1"].cpu().numpy() / 3
    assert np.allclose(x, T["a"]["weighted_f1"])


def test_acceptance_limits():
    o = {s: .7 for s in N.SPLITS}; assert N.acceptance({**o, "rs0": .719}, o)["reproduced"] and not N.acceptance({**o, "released": .721}, o)["reproduced"] and not N.acceptance({**o, **{s: .711 for s in N.RS}}, o)["reproduced"]


def test_wz_solver_without_the_pair_term_is_multinomial_regression():
    from sklearn.linear_model import LogisticRegression
    c, core, bench, ad = N.tools(); r = np.random.default_rng(0); y = np.r_[np.arange(9), r.integers(0, 9, 291)]; X = [r.normal(size=(300, 6)) + y[:, None] * .2 for _ in range(6)]; f, n = N.fit_wz(bench, core, X, y, 3.0); h = core.PairHead(1.0); h.fit_stats(X); F = h.features(X); q = LogisticRegression(C=3.0, max_iter=5000, tol=1e-9).fit(F, y); assert np.abs(f(X) - q.predict_proba(F)).max() < 5e-3


def test_only_per_class_measures_get_a_diagnosis_name(): n = [f"d{k}" for k in range(9)]; assert [N.nice_name(m, n) for m in ("weighted_f1", "macro_f1", "accuracy", "recall_1", "precision_8")] == ["weighted_f1", "macro_f1", "accuracy", "recall: d1", "precision: d8"]


@pytest.mark.skipif(not (N.OUT / "measures.csv").exists(), reason="not written yet")
def test_committed_tables():
    c = pd.read_csv(N.OUT / "confusion_matrices.csv"); m = pd.read_csv(N.OUT / "measures.csv"); p = pd.read_csv(N.OUT / "per_split.csv"); order = list(dict.fromkeys(c.true))
    for q in p.itertuples(): t = c[(c.model == q.model) & (c.split == q.split)].pivot(index="true", columns="predicted", values="images").loc[order, order].to_numpy(); assert t.sum() == q.images and np.isclose(np.trace(t) / t.sum(), q.accuracy)
    assert set(p.model) == set(N.MODELS) and len(p) == 18 and (m.label == "*").all(); v = m[m.quantity == "value"]; assert v.groupby(["split", "model"]).measure.nunique().eq(22).all() and {"weighted_f1", "macro_f1"} <= set(m.measure) and set(x.split(": ")[1] for x in m.measure if ": " in x) == set(order)


def nine(**k): p = np.full((2, 9), 1 / 9); d = pd.DataFrame({"image": ["ISIC_0000001", "ISIC_0000002"], "study": "A80", "split": "rs0", "model": "WZ", "test_condition": "unmodified", "label": [0, 8], **{f"p{j}": p[:, j] for j in range(9)}, "group": [0, 1]}); return d.assign(**k)


def test_nine_class_whitelist():
    N.check_nine(nine())
    for c in ("patient_id", "sex", "age_approx", "lesion_id", "diagnosis"):
        with pytest.raises(ValueError): N.check_nine(nine(**{c: "x"}))
    for k in ({"image": ["IL_0000001", "ISIC_0000002"]}, {"image": ["/a/ISIC_0000001.JPG", "ISIC_0000002"]}, {"group": ["IL_1", "IL_2"]}, {"label": [0, 9]}, {"p0": [.9, .9]}, {"model": "IL_7"}):
        with pytest.raises(ValueError): N.check_nine(nine(**k))


def test_marked_images_follow_from_id_and_label():
    """Unmarked test images have the clean probabilities in both disc versions; marked ones do not."""
    Z = N.from_committed()
    for s in N.RS:
        for a in ("WZ", "T4-9-Z"): z = Z[(a, s)]; c = z["clean"][np.isin(z["rows"], z["disc_rows"])]; m = z["marked"]; assert (z["inside"][~m] == c[~m]).all() and (z["outside"][~m] == c[~m]).all() and (z["inside"][m] != c[m]).any(1).mean() > .99
