"""A80 Part 5: no count below 5 is shown or follows by subtraction."""
import numpy as np, pandas as pd, pytest
import fo, fo_population as Q


def test_pool_leaves_no_small_cell():
    r = np.random.default_rng(0)
    for _ in range(300):
        t = pd.DataFrame(r.choice([0, 0, 1, 2, 3, 6, 9, 40], size=(8, 2)), index=[*"abcdefg", Q.NA], columns=["x", "y"]); t.insert(0, "all", t.sum(axis=1)); q = Q.pool(t); assert not ((q > 0) & (q < 5)).any().any()
        if q.sum().sum(): d = t.sum() - q.sum(); assert (d == 0).all() or Q.POOL not in q.index


def test_large_categories_stay(): t = pd.DataFrame({"all": [100, 50, 3, 4]}, index=[*"abcd"]); q = Q.pool(t); assert list(q["all"]) == [100, 50, 7]


@pytest.mark.skipif(not (Q.POP / "distributions.csv").exists(), reason="not written yet")
def test_committed_tables():
    d = pd.read_csv(Q.POP / "distributions.csv"); c = pd.read_csv(Q.POP / "counts.csv"); assert d.images.min() >= 5 and c.images.min() >= 5; w = d.pivot_table(index=["dataset", "variable", "category"], columns="column", values="images", fill_value=0); assert (w["label 1"] + w["label 0"] == w["all"]).all()
    s = d[d.column == "all"].groupby(["dataset", "variable"]).images.sum(); n = c[c.column == "all"].set_index("dataset").images; assert all(v == n[k[0]] or 0 < n[k[0]] - v for k, v in s.items()); assert not d.astype(str).apply(lambda x: x.str.contains(r"I[PL]_\d", regex=True)).any().any()
