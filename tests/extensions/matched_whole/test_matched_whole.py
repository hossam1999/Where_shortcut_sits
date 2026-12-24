"""A86, protocol section 6 step 2: made-up data only; no real image, feature, label or score is read."""
import inspect, re
from pathlib import Path
import numpy as np, pandas as pd, pytest
import mw, mw_run
from mw import cm, lc
from test_combined_method import made_up, no_test


@pytest.fixture(scope="module")
def m(): q = lc.cpu_mods(); q.torch.set_num_threads(2); return q


class Made:
    """A made-up view: 2,048 columns per image; the disc moves some of them."""
    def __init__(self, R, seed=0, shift=.6):
        r = np.random.default_rng(seed); n = len(R["y"]); X = r.normal(size=(n, 2048)); X[:, :40] += .25 * R["y"][:, None]; self.p = {i: j for j, i in enumerate(R["ids"])}; D = np.zeros(2048); D[40:140] = shift; self.X = {"clean": X, "inside": X + D, "outside": X - D}
    def get(self, v, ids): return self.X[v][[self.p[str(i)] for i in ids]].copy()


def sets(m, R): return m.St.a8_sets("x", raw=[R])[0]


# ------------------------------------------------------------------ Part 1
def test_the_whole_view_arm_is_a1s_own_code(m):
    R, _ = made_up(labels=0); V = Made(R); h = mw.fit_view(m, V, R, "inside", .5, 1.0); t = R["tr"]; X = V.get("clean", R["ids"][t]); X[R["pres_tr"]] = V.get("inside", R["ids"][t][R["pres_tr"]]); a = m.A.Arm("A1", .5, 1.0).fit([None] * 4 + [np.c_[X, X * 0 + 7]], R["y"][t])           # A1 with a ring view beside it: only the first 2,048 columns count
    assert np.array_equal(h.m.weights, a.m.weights); va = mw.one_view(V, R["ids"][R["va"]], R["pres_va"], "inside"); P = mw.pack_view(m, h, va); assert np.abs(cm.predict(m, P, [va[4]]) - h.predict_proba(va)).max() < 1e-12


def test_disc_features_only_for_marked_rows(m):
    R, _ = made_up(labels=0); V = Made(R); t = R["te"]; X = mw.one_view(V, R["ids"][t], R["pres_te"], "outside")[4]; c = V.get("clean", R["ids"][t]); p = R["pres_te"]; assert np.array_equal(X[~p], c[~p]) and (X[p] != c[p]).any(1).all() and np.array_equal(mw.one_view(V, R["ids"][t], p, "clean")[4], c)


def test_selection_follows_a1s_rule_and_never_sees_test_rows(m, monkeypatch):
    monkeypatch.setattr(mw, "CS", (0.3, 3.0)); R, _ = made_up(labels=0); V = Made(R); a, ga, _ = mw.select_view(m, V, no_test(R), "inside"); y = R["y"].copy(); y[R["te"]] = np.random.default_rng(1).permutation(1 - y[R["te"]]); b, gb, _ = mw.select_view(m, V, no_test({**R, "y": y}), "inside"); assert a == b and ga == gb
    best = max(q["val"] for q in ga.values()); assert (a["alpha"], a["C"]) == min(tuple(map(float, k.split("|"))) for k, q in ga.items() if q["val"] == best)


def test_failed_settings_are_excluded_and_an_arm_without_a_setting_fails(m):
    sc = {(0.5, 1.0): .9, (1.0, 1.0): .8, (1.0, 3.0): .8}; assert mw.pick(m, sc, {})[0] == (0.5, 1.0) and mw.pick(m, sc, {(0.5, 1.0): "x"}) == ((1.0, 1.0), "ok") and mw.pick(m, sc, {(0.5, 1.0): "x", (1.0, 1.0): "x"}) == ((1.0, 3.0), "ok"); k, s = mw.pick(m, sc, dict.fromkeys(sc, "x")); assert k is None and s.startswith("failed")


# ------------------------------------------------------------------ Part 2
def test_equal_weights_give_t0_back(m):
    R, _ = made_up(); S = sets(m, R); F, _ = mw.fit_t0(m, S, mw.t0_labels(R), "T0")
    for c in mw.CS: h, _, v = m.St.fit8("T0", S, c, 0.0); assert np.array_equal(F[c][1].W, h.W) and F[c][0] == v
    c, _, _ = mw.select_t0(m, S, mw.t0_labels(R), "T0"); d, _ = m.St.select8(S, "T0"); assert c["C"] == d["C"] and c["val_mean_auroc"] == d["val_mean_auroc"]


def test_without_an_eligible_label_erasure_and_weights_equal_t0(m):
    R, _ = made_up(); S = sets(m, R); A = np.zeros((len(R["tr"]), 2), int); A[0] = 1; T, _ = mw.fit_t0(m, S, A, "T0")
    for a in ("E0", "R0"): F, i = mw.fit_t0(m, S, A, a); assert all(np.array_equal(F[c][1].W, T[c][1].W) for c in mw.CS), a; assert i.get("erased", []) == [] and i.get("weights", {"artifacts": []})["artifacts"] == []


def test_labels_are_t2s_on_t0s_rows(m):
    R, A = made_up(); S = sets(m, R); L = mw.t0_labels(R); n = len(R["tr"]); assert np.array_equal(L[:, 0], R["pres_tr"].astype(int)) and np.array_equal(L[:, 1:], A[:n]) and L.shape[1] == S["trip"][4].shape[1]
    B, _ = S["t0"]; c = R["clean"](R["tr"]); side = np.array([m.X.t0_position(i) for i in R["ids"][R["tr"]]])
    for i in range(n): v = "clean" if not L[i, 0] else side[i]; w = c if v == "clean" else R["disc"](R["tr"], v); assert np.array_equal(B[0][i], w[0][i])


def test_erasure_is_within_class_leace_and_removes_the_linear_label(m):
    R, _ = made_up(n=400, d=5); S = sets(m, R); A = mw.t0_labels(R); F, i = mw.fit_t0(m, S, A, "E0", settings=(1.0,)); B, y = S["t0"]; assert i["erased"] == [0, 1, 2]; f = m.X.leace_dxd(np.concatenate(B, 1), y, A[:, i["erased"]]); P = F[1.0][2]; Z = cm.apply((P["e_mu"], P["e_L"], P["e_R"]), B); assert np.abs(np.concatenate(Z, 1) - f(np.concatenate(B, 1))).max() < 1e-9


def test_weights_balance_the_disc_inside_each_label(m):
    R, _ = made_up(n=400); A = mw.t0_labels(R); y = R["y"][R["tr"]]; w, i = cm.rake_labels(m, A, y); W = mw.fc.rw_all(m, A, y)[0]; assert np.array_equal(w, W)
    for c in (0, 1): q = y == c; assert np.abs((w[q, None] * A[q]).sum(0) / w[q].sum() - A.mean(0)).max() < 1e-5 and np.isclose(w[q].mean(), 1)


def test_shuffled_test_labels_change_no_setting(m):
    R, _ = made_up(); y = R["y"].copy(); y[R["te"]] = 1 - y[R["te"]]
    for a in ("E0", "R0"): x, z = (mw.select_t0(m, sets(m, no_test(q)), mw.t0_labels(q), a)[:2] for q in (R, {**R, "y": y})); assert x == z


def test_selection_code_hands_over_no_test_rows(): s = inspect.getsource(mw_run.select); assert "Q.no_test(Q.full(" in s and "pres_te" not in s and 'S["test"]' not in s


# ------------------------------------------------------------------ analysis
def table(seed=0, n=120, splits=2, same=False):
    r = np.random.default_rng(seed); T = []
    for k in range(splits):
        y = r.integers(0, 2, n); g = r.integers(0, 60, n); keep = r.random(n) < .8; base = {q: r.normal(size=n) + y for q in mw.COND.values()}
        for a in ("A1-in", "A1-out", "B1-in", "B1-out", "T0", "E0", "R0", "C2", "T4"):
            for t in mw.COND.values():
                s = 1 / (1 + np.exp(-(base[t] if same else base[t] + r.normal(size=n)))); d = pd.DataFrame({"image": [f"s{k}i{j}" for j in range(n)], "split": k, "model": a, "test_condition": t, "label": y, "score": s, "group": g}); T.append(d)
                if a[1:3] == "1-" and t == mw.COND["inside" if a.endswith("-in") else "outside"]: T.append(d[keep].assign(test_condition=t + mw.VISIBLE))
    return pd.concat(T, ignore_index=True)


def test_identical_classifiers_give_zero(m):
    d = table(same=True); R = mw.part1(m.boot, "PAD", d) + mw.part2(m.boot, "PAD", d[~d.test_condition.str.endswith(mw.VISIBLE)]); q = [r for r in R if r["kind"] in ("primary", "contrast", "visible discs")]; assert len(q) == 2 + 2 + 2 + 7 * 4 and all(r["estimate"] == r["lo95"] == r["hi95"] == 0 for r in q); assert all(r["result"] == "includes 0" for r in q if r["kind"] == "primary") and sum(r["kind"] == "primary" for r in R) == 4


def test_estimates_and_worse_position_per_draw(m, monkeypatch):
    from sklearn.metrics import roc_auc_score
    d = table(3); pt, D, S = mw.draws(m.boot, d[d.model.isin(["T0", "E0"]) & ~d.test_condition.str.endswith(mw.VISIBLE)], n=300)
    for (a, t), v in pt.items(): q = d[(d.model == a) & (d.test_condition == t)]; assert abs(v - np.mean([roc_auc_score(g.label, g.score) for _, g in q.groupby("split")])) < 1e-12
    W = lambda a: np.minimum(D[(a, "disc inside")], D[(a, "disc outside")]); assert (W("T0") == D[("T0", "disc inside")]).any() and (W("T0") == D[("T0", "disc outside")]).any(); monkeypatch.setattr(mw, "B", 300); R = mw.part2(m.boot, "PAD", d[~d.test_condition.str.endswith(mw.VISIBLE)]); r = next(r for r in R if r["quantity"] == "E0 - T0, worse position"); full = mw.draws(m.boot, d[~d.model.str.contains("1-") & ~d.test_condition.str.endswith(mw.VISIBLE)])[1]; z = {a: np.minimum(full[(a, "disc inside")], full[(a, "disc outside")]) for a in ("T0", "E0")}; assert np.isclose(r["lo95"], np.percentile(z["E0"] - z["T0"], 2.5))


def test_rows_that_differ_between_classifiers_are_refused(m):
    d = table(); d.loc[d.index[(d.model == "E0")][0], "image"] = "other"
    with pytest.raises(AssertionError): mw.draws(m.boot, d[d.model.isin(["T0", "E0"])], n=20)


def test_wording_and_the_two_general_rules():
    r = dict(result="above 0", mask=.45, mask_unmodified=.85); assert mw.wording_m("X", "inside", r) == "In X, masking still helped with the disc on the lesion, although it lost most of its discrimination"; assert mw.wording_m("X", "inside", {**r, "mask": .80}) == "In X, masking still helped with the disc on the lesion"
    assert mw.wording_m("X", "inside", {**r, "result": "includes 0"}).endswith("no benefit of masking was shown") and mw.wording_m("X", "inside", {**r, "result": "below 0"}).endswith("masking was worse than the whole image") and "not kept" in mw.wording_m("X", "outside", {**r, "result": "includes 0"}) and "is kept" in mw.wording_m("X", "outside", r)
    assert mw.wording_r("X", "E0", r) == "Erasure alone also reduced the harm of the disc in X" and mw.wording_r("X", "R0", {"result": "includes 0"}) == "Reweighting alone was not shown to help in X"
    P = lambda i, e: [{"kind": "primary", "part": 1, "position": "inside", "set": s, "result": x} for s, x in zip(mw.SETS, i)] + [{"kind": "primary", "part": 2, "quantity": "E0 - T0", "set": s, "result": x} for s, x in zip(mw.SETS, e)]; a, n, b = "above 0", "includes 0", "below 0"
    o = mw.overall(P((n, b, n), (a, n, a))); assert o["masking_gave_no_benefit_stays_a_general_statement"] and o["heading_balanced_copies_vs_erasure_is_changed"]; o = mw.overall(P((n, a, n), (a, n, b))); assert not o["masking_gave_no_benefit_stays_a_general_statement"] and not o["heading_balanced_copies_vs_erasure_is_changed"]


def test_registered_constants():
    t = (mw.DOC / "PROTOCOL.md").read_text(); assert mw.SEED == 20261224 and "seed 20261224" in t and mw.B == 10_000 and mw.MIN_VALID == 9_900 and abs(mw.LEVEL - 99.17) < .005 and mw.CS == cm.CS and mw.ALPHAS == (0.5, 1.0) and set(mw.SETS) == {"BCN20000", "PAD", "HAM10000"}


def test_ham_names_are_hashed_as_in_the_original_study():
    R = {"ids": np.array(["ISIC_0027419.jpg", "ISIC_0025030.jpg"]), "y": 1}; q = mw_run.head_rows(R, "HAM10000"); assert list(q["ids"]) == ["ISIC_0027419", "ISIC_0025030"] and q["y"] == 1 and mw_run.head_rows(R, "PAD") is R and mw_run.head_rows(R, "BCN20000") is R
    s = (mw.EXT / "a7_a8_pad/stages.py").read_text(); assert 'st = np.array([Path(n).stem for n in nm])' in s and 'split_from_table(st, t.mal' in s; assert inspect.getsource(mw_run).count("head_rows(R, s)") == 4
