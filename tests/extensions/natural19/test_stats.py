"""Trap-set tables, the EPVT comparison and the analysis."""
import numpy as np, pandas as pd, pytest
from sklearn.metrics import roc_auc_score
import n19 as N, n19_run as R
have = pytest.mark.skipif(not N.TRAPS.exists(), reason="trap sets not here")


def test_labels_are_binarised_above_the_threshold(tmp_path, monkeypatch):
    d = pd.DataFrame({"image": ["ISIC_0000001_downsampled", "ISIC_0000002"], **{a: [.6, .6001] for a in N.ARTS}, "label": [1, 0]}); [d.to_csv(tmp_path / f"{p}_bias_1_9.csv") for p in ("train", "val", "test")]; monkeypatch.setattr(N, "TRAPS", tmp_path); t = N.split_table("train", "1", 9)
    assert t.image.tolist() == ["ISIC_0000001", "ISIC_0000002"] and (t[N.ARTS].to_numpy() == [[0] * 8, [1] * 8]).all()
    for p in ("val", "test"): assert list(N.split_table(p, "1", 9).columns) == ["image", "label"]                            # artifact labels of other parts never leave the loader
    with pytest.raises(AssertionError): N.split_set("1", 9)                                                                    # an image in two parts stops the study


@have
def test_registered_split_checks():
    s = N.epvt_scores()
    for b, k in N.SETS: D = N.split_set(b, k); k == 1 and N.check_epvt(b, D["test"], s)
    bad = D["test"].copy(); bad.loc[0, "label"] = 1 - bad.label[0]
    with pytest.raises(AssertionError): N.check_epvt("0.9", bad, s)


@have
def test_the_epvt_comparison_returns_the_committed_values():
    s = N.epvt_scores()
    for b, want in (("1", .6963), ("0.9", .7750)): e = s[s.bias == float(b)]; t = e[e.seed == 0][["image", "label"]].assign(p1=np.linspace(0, 1, (e.seed == 0).sum())); u = {i: i for i in t.image}; a, ep, d, _, _, per = R.q1(u, t, e, n=20); assert round(ep, 4) == want and a == pytest.approx(roc_auc_score(t.label, t.p1)) and len(per) == 5


def fake(better="T4", n=80, pool=150, seed=0, shift=1.5):
    r = np.random.default_rng(seed); ids = np.array([f"i{j}" for j in range(pool)]); lab = (r.random(pool) < .35).astype(int); P, E = [], {}
    for b, k in N.SETS:
        q = r.choice(pool, n, replace=False)
        for a in N.ARMS: P.append(pd.DataFrame({"bias": b, "split": k, "test": "own", "arm": a, "image": ids[q], "label": lab[q], "p1": 1 / (1 + np.exp(-(r.normal(size=n) + (shift if a == better else .3) * lab[q])))}))
        if k == 1: E[b] = pd.concat([pd.DataFrame({"seed": s, "image": ids[q], "label": lab[q], "score": r.normal(size=n) + .3 * lab[q]}) for s in range(5)]).sample(frac=1, random_state=2)
    return pd.concat(P), E, {i: f"L{int(i[1:]) // 2}" if int(i[1:]) % 5 else np.nan for i in ids}


rows = lambda a: {(r["quantity"], r.get("unit", "")): r for r in a["rows"]}


def test_signs_wording_and_point_estimates():
    P, E, les = fake("T4"); r = rows(R.analyse(P, E, les, n=400)); a = r[("Q1: T4 - EPVT, bias 1, split 1", "lesion groups")]; b = r[("Q2: T4 - T3, bias 1, mean of splits 1-5", "lesion groups")]; assert a["lo975"] > 0 and a["result"] == "No verdict (too few valid draws)" and b["lo975"] > 0
    f = lambda k, x: (lambda g: roc_auc_score(g.label, g.p1))(P[(P.bias == "1") & (P.split == k) & (P.arm == x)]); assert b["estimate"] == pytest.approx(np.mean([f(k, "T4") - f(k, "T3") for k in range(1, 6)]), abs=1e-12); g = P[(P.bias == "1") & (P.split == 1) & (P.arm == "T4")]; assert a["estimate"] == pytest.approx(np.mean([f(1, "T4") - roc_auc_score(q.label, q.score) for _, q in E["1"].groupby("seed")]), abs=1e-12)
    P, E, les = fake("T3"); assert rows(R.analyse(P, E, les, n=400))[("Q2: T4 - T3, bias 1, mean of splits 1-5", "lesion groups")]["hi975"] < 0


def test_registered_wording():
    q = lambda lo, hi, n=10000: {"lo975": lo, "hi975": hi, "n_valid": n}
    for w in (R.W1, R.W2): assert [R.wording(w, q(*x)) for x in ((.01, .1), (-.01, .1), (-.1, -.01))] == list(w) and R.wording(w, q(.01, .1, 9899)).startswith("No verdict")
    assert [R.published_wording(x) == "Above the published value" for x in (.7509, .751, .8, .7461)] == [False, True, True, False]


def test_bootstrap_equals_the_projects_crossed_bootstrap_with_lesion_groups():
    """wtss.stats_crossed.replicates (P6's estimator) with the group name in place of the image name gives the same draws, for Q1 and Q2; so weights are shared across splits and arms."""
    import sys; sys.path.insert(0, str(N.ROOT / "src")); from wtss.stats_crossed import replicates
    P, E, les = fake(); im = sorted(set(P.image)); u = dict(zip(im, N.groups_of(im, les))); g = lambda k, a: P[(P.bias == "1") & (P.split == k) & (P.arm == a)]; t = g(1, "T4"); U = lambda d: [str(u[i]) for i in d.image]; terms = []
    for s in range(5): e = E["1"][E["1"].seed == s].set_index("image").loc[t.image]; terms += [(s, 1.0, U(t), t.label, t.p1), (s, -1.0, U(t), e.label, e.score)]
    _, want = replicates(terms, 500, 7); _, _, d, _, _, _ = R.q1(u, t, E["1"], n=500, seed=7); assert np.allclose(d, want, atol=1e-12)
    _, want = replicates([(0, c / 5, U(g(k, a)), g(k, a).label, g(k, a).p1) for k in range(1, 6) for a, c in (("T4", 1.0), ("T3", -1.0))], 500, 7); _, D, _ = R.Boot(u, 500, 7).run({(k, a): (tuple(g(k, a).image), g(k, a).label.to_numpy(), g(k, a).p1.to_numpy()) for k in range(1, 6) for a in ("T4", "T3")}); assert np.allclose(np.mean([D[(k, "T4")] - D[(k, "T3")] for k in range(1, 6)], 0), want, atol=1e-12)


def test_lesion_groups(): assert N.groups_of(["a", "b", "c", "d"], {"a": "L1", "b": "L1", "c": np.nan}).tolist() == ["lesion:L1", "lesion:L1", "c", "d"]


def test_row_mismatch_is_refused():
    P, E, les = fake(); E["1"] = E["1"][E["1"].image != E["1"].image.iloc[0]]
    with pytest.raises(KeyError): R.analyse(P, E, les, n=10)


def test_a_one_class_subset_is_reported_as_undefined():
    P, E, les = fake(); u = {i: i for i in set(P.image)}; r = R.subset_rows(P, u, lambda k, g: (g.label == 0).to_numpy(), "s", "benign only", n=20); assert all(np.isnan(q["estimate"]) and "one class" in q["result"] for q in r); r = R.subset_rows(P, u, lambda k, g: np.ones(len(g), bool), "s", "all", n=50); assert len(r) == 3 and r[2]["estimate"] == pytest.approx(r[0]["estimate"] - r[1]["estimate"], abs=1e-12)


def test_marker_is_written_once(tmp_path):
    R.start(tmp_path / "scored/x.started")
    with pytest.raises(FileExistsError): R.start(tmp_path / "scored/x.started")


@have
def test_tables_can_be_written_from_synthetic_statistics_and_quote_committed_values():
    import n19_report as T
    c = {m.split(" ")[0]: (a, b) for m, a, b, _ in T.committed()}; assert [round(x, 3) for x in c["vF-img-PD"]] == [.743, .804] and [round(x, 3) for x in c["v7L"]] == [.779, .818] and c["ERM"] == (.668, .762)
    P, E, les = fake(); U = [P[(P.split == 1) & P.arm.isin(["T4", "T3", "N0"])].assign(test="unbiased")]; S = R.analyse(pd.concat([P, *U]), E, les, n=30); un = {i: i for i in set(P.image)}; S["rows"] += R.subset_rows(P, un, lambda k, g: np.ones(len(g), bool), "subset", "all", n=20) + R.subset_rows(P, un, lambda k, g: (g.label == 0).to_numpy(), "artifact group", "benign", n=20)
    for b in ("1", "0.9"): S["rows"] += [R.row("unbiased check", f"{a}, test_bias_0_1, trained at bias {b}", .5, None, images_per_split="3", melanoma_per_split="1") for a in ("T4", "T3", "N0", "EPVT", "T4 - EPVT")]
    ok = {"C": 1.0, "lambda": .1, "val_auroc": .9, "n_failed_candidates": 1, "status": "ok"}; n = [N.name(*q) for q in N.SETS]; keys = ["train_images", "train_melanoma", "val_images", "test_images", "test_melanoma", "test_images_whose_lesion_is_in_training", "test_without_lesion_id"]; k = {"kept": 1, "kept_melanoma": 1}
    t = T.tables(S, {"sets": {s: {"choices": {a: ok for a in N.ARMS}} for s in n}}, {"sets": [{"set": s, **{q: 1 for q in keys}} for s in n]}, {"sets": {s: {"train": k, "val": k} for s in n}}); assert "undefined" in t and "nan" not in t and all(l.startswith(("| * |", "| Label |", "|---")) for l in t.splitlines() if l.startswith("|"))


def test_quantities_are_unique(): P, E, les = fake(); q = [(r["quantity"], r.get("unit", "")) for r in R.analyse(P, E, les, n=20)["rows"]]; assert len(q) == len(set(q))
