"""A80 Part 4: licence check, selection rule, committed files."""
import numpy as np, pandas as pd, pytest
import fo_examples as X


def test_licence_is_an_exact_whitelist():
    assert X.allowed("CC-0") and X.allowed("CC-BY")
    for q in ("CC-BY-NC", "CC-BY-NC-SA", "cc-by", "", None, float("nan"), "CC-BY "): assert not X.allowed(q)


def test_melanoma_needs_the_isic_diagnosis():
    assert X.is_melanoma("Malignant; Malignant melanocytic proliferations (Melanoma); Melanoma in situ") and not X.is_melanoma("Benign; Benign melanocytic proliferations; Nevus") and not X.is_melanoma("Malignant; Basal cell carcinoma") and not X.is_melanoma(None)


def test_rank_is_by_distance_to_the_cell_median_with_ties_by_id():
    d = X.rank(pd.DataFrame({"cell": ["a"] * 5 + ["b"], "image": list("vwxyz") + ["q"], "change": [0., .1, .2, .3, .9, 5.]})); a = d[d.cell == "a"]; assert list(a.image[:3]) == ["x", "w", "y"] or np.isclose(a.distance.iloc[1], a.distance.iloc[2]); assert list(a["rank"]) == [1, 2, 3, 4, 5] and d[d.cell == "b"]["rank"].item() == 1
    t = X.rank(pd.DataFrame({"cell": "a", "image": ["c", "b", "a"], "change": [1., 1., 1.]})); assert list(t.image) == ["a", "b", "c"]


def test_outline_is_transparent_and_scaled():
    m = np.zeros((400, 600), bool); m[100:300, 200:400] = True; o = np.asarray(X.outline(m, 300)); assert o.shape == (200, 300, 4) and (o[..., 3] > 0).any() and o[0, 0, 3] == 0 and o[100, 150, 3] == 0


def test_committed_examples(): X.verify()


def test_every_cell_has_three_and_masked_views_match_the_disc_rule():
    d = pd.read_csv(X.OUT / "examples.csv"); assert d.cell.nunique() == 8 and (d.groupby("cell")["rank"].nunique() == 3).all(); s = d[(d.study == "A74") & (d.version == "disc_outside") & (d["view"] == "masked")].set_index("isic_id").score_masked_classifier_trained_inside; u = d[(d.study == "A74") & (d.version == "unmodified") & (d["view"] == "masked")].set_index("isic_id").score_masked_classifier_trained_inside; assert np.allclose(s, u.loc[s.index], atol=1e-9)
