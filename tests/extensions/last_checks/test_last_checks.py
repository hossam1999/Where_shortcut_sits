"""A88, tests on made-up data (protocol section 7, step 2); no real image, feature, label or score is read."""
import inspect, json
import numpy as np, pandas as pd, pytest
import lx, lx_run
fc, lc, mw, rt = lx.fc, lx.lc, lx.mw, lx.rt


@pytest.fixture(scope="module")
def m(): q = lc.cpu_mods(); q.torch.set_num_threads(2); return q


def feats(link=60, seed=1, n=200, s=0):
    """A made-up HIBA: five folds, patients of two images, whole view of 2,048 columns; the disc moves some of them."""
    r = np.random.default_rng(s); y = (r.random(n) < .4).astype(int); X = r.normal(size=(n, 2048)); X[:, :40] += .3 * y[:, None]; D = np.zeros(2048); D[40:140] = .6; d = pd.DataFrame({"image": [f"i{j:04d}.jpg" for j in range(n)], "y": y, "fold": np.arange(n) // 2 % 5, "group": (np.arange(n) // 2).astype(str)}); return fc.link_feats({"clean": X, "inside": X + D, "outside": X - D}, d, link, seed)


def b1(m, F, k, v, monkeypatch): monkeypatch.setattr(lc, "CS", (0.3, 3.0)); return lc.select_a1(m, F, k, v)


# ------------------------------------------------------------------ the assignment without a link
def test_disc_without_a_link_is_independent_of_the_label():
    ids = [f"ISIC_{j:07d}.jpg" for j in range(40_000)]; p = lx.unlinked(ids); assert abs(p.mean() - .5) < .01 and list(inspect.signature(lx.unlinked).parameters) == ["names"]
    for s in range(3): y = np.random.default_rng(s).random(len(ids)) < .2; assert abs(p[y].mean() - p[~y].mean()) < .02
    assert np.array_equal(p[:50], lx.unlinked(ids[:50])) and np.array_equal(p[::-1][:50], lx.unlinked(ids[::-1][:50])) and np.array_equal(p[:50], lx.unlinked([i[:-4] for i in ids[:50]]))


def test_it_is_not_the_assignment_of_an_earlier_study(m):
    from wtss.synthetic import presence_vector
    ids = [f"ISIC_{j:07d}" for j in range(5000)]; p = lx.unlinked(ids)
    for env in ("train_corr", "test_rev"): q = np.asarray(presence_vector(ids, [0, 1] * 2500, 0, env), bool); y = np.array([0, 1] * 2500); assert all(abs(p[(y == c) & q].mean() - .5) < .08 for c in (0, 1))


def test_added_features_reach_only_their_images(tmp_path, monkeypatch):
    r = np.random.default_rng(0); (tmp_path / "a/feats").mkdir(parents=True); (tmp_path / "b/feats").mkdir(parents=True); A = {v: r.normal(size=(4 if v == "clean" else 2, 2048)).astype(np.float32) for v in lx.VIEWS}; B = {v: r.normal(size=(3, 2048)).astype(np.float32) for v in lx.POS}
    (tmp_path / "a/names.json").write_text(json.dumps({"S": {"clean": list("wxyz"), "inside": list("wx"), "outside": list("wx")}})); (tmp_path / "b/names.json").write_text(json.dumps({"S": {"new": ["y", "z"], "check": ["w"]}})); [np.save(tmp_path / f"a/feats/S_{v}_pd_whole.npy", A[v]) for v in A]; [np.save(tmp_path / f"b/feats/S_{v}_pd_whole.npy", B[v]) for v in B]
    monkeypatch.setattr(mw, "PRIV", tmp_path / "a"); monkeypatch.setattr(lx, "PRIV", tmp_path / "b"); V = lx.View("S", "whole"); X = mw.one_view(V, list("wxyz"), [True, False, True, False], "inside")[4]
    assert np.array_equal(X, np.stack([A["inside"][0], A["clean"][1], B["inside"][0], A["clean"][3]]).astype(float)) and np.array_equal(V.get("outside", ["w"])[0], A["outside"][0].astype(float))            # the check image keeps A86's features


# ------------------------------------------------------------------ Part 1: selection
def test_shuffled_test_labels_and_other_test_features_change_no_setting(m, monkeypatch):
    F = feats(); te = lc.split_rows(F.fold, 0)["test"]; a = b1(m, F, 0, "inside", monkeypatch); G = feats(); G.y = F.y.copy(); G.y[te] = 1 - G.y[te]; G.rev = ~G.rev; G.M = {v: x.copy() for v, x in F.M.items()}
    for v in G.M: G.M[v][te] += 9
    b = b1(m, G, 0, "inside", monkeypatch); assert a == b and a[0]["status"] == "ok"


def test_the_disc_position_of_training_matters_and_the_link_too(m, monkeypatch):
    F = feats(); a, b = (b1(m, F, 0, v, monkeypatch)[0]["weights_sha1"] for v in lx.POS); c = b1(m, feats(link=90), 0, "inside", monkeypatch)[0]["weights_sha1"]; assert len({a, b, c}) == 3


def test_links_are_a83s():
    y = np.random.default_rng(0).integers(0, 2, 8000); i = [f"i{j}" for j in range(8000)]
    for l in lx.LINKS: p = fc.assign(i, y, l, 2); assert abs(p[y == 1].mean() - l / 100) < .02 and abs(p[y == 0].mean() - 1 + l / 100) < .02
    assert lx.LINKS == (50, 60, 70, 80, 90) and lx.SEEDS == (0, 1, 2, 3, 4) and "fc.link_feats(" in inspect.getsource(lx_run.whole) and "rt.guard()" in inspect.getsource(lx_run.select) and "equals_A83_B1" in inspect.getsource(lx_run.freeze)


# ------------------------------------------------------------------ analysis
def base(s=0, n=300, ks=(0, 1)): r = np.random.default_rng(s); return [pd.DataFrame({"split": k, "image": [f"s{k}i{j}" for j in range(n)], "label": r.integers(0, 2, n), "group": r.integers(0, 120, n) + 1000 * k}) for k in ks]


def scores(b, r, up=1.0): return 1 / (1 + np.exp(-(up * b.label + r.normal(size=len(b)))))


def rows1(same, up=0.0):
    r = np.random.default_rng(1); T = []
    for b in base():
        for l in lx.LINKS:
            for s in lx.SEEDS:
                for v in lx.POS: x = scores(b, r); T += [b.assign(model=f"{q}-{lx.SHORT[v]}", link=l, seed=s, test_condition=lx.COND[v], score=x if q == "A1" or same else scores(b, r, 1.0 + up)) for q in ("A1", "B1")]
    return pd.concat(T, ignore_index=True)


def test_equal_classifiers_give_zero_in_part_1(m):
    R, F = lx.part1(m.boot, rows1(True), 300); q = [r for r in R if r["kind"] in ("primary", "contrast", "gain difference")]; assert len(q) == 4 + 6 + 5 and all(r["estimate"] == r["lo95"] == r["hi95"] == 0 for r in q) and all(r["result"] != "above 0" for r in R if r["kind"] == "primary") and len(F) == 50 and all(f["estimate"] == 0 for f in F)


def test_part_1_is_the_mean_of_assignments_and_folds(m, monkeypatch):
    from sklearn.metrics import roc_auc_score
    d = rows1(False); monkeypatch.setattr(lx, "MIN_VALID", 200); R, F = lx.part1(m.boot, d, 300); A = d.groupby(["model", "link", "seed", "split"]).apply(lambda g: roc_auc_score(g.label, g.score)).groupby(level=[0, 1]).mean(); r = next(r for r in R if r["quantity"] == "W: mask - whole image, link 70/30, disc outside"); assert abs(r["estimate"] - (A[("A1-out", 70)] - A[("B1-out", 70)])) < 1e-12 and r["kind"] == "primary" and r["lo9875"] <= r["lo95"] <= r["estimate"] <= r["hi95"] <= r["hi9875"]
    f = [x["estimate"] for x in F if x["link"] == "70/30" and x["position"] == "outside"]; assert np.isclose(np.mean(f), r["estimate"]) and r["smallest_assignment"] == min(f) and np.isclose(r["sd_over_assignments"], np.std(f, ddof=1)); G = lambda v: next(r for r in R if r["quantity"] == f"W: mask - whole image, link 60/40, disc {v}")["estimate"]; g = next(r for r in R if r["quantity"].endswith("minus inside, link 60/40")); assert np.isclose(g["estimate"], G("outside") - G("inside"))
    assert [r["quantity"] for r in R[:4]] == [r["quantity"] for r in R if r["kind"] == "primary"] and {(r["link"], r["position"]) for r in R[:4]} == {(l, v) for l in ("60/40", "70/30") for v in lx.POS}


def rows3(same):
    r = np.random.default_rng(2); T = []
    for b in base():
        for t in ("unmodified", *lx.NOLINK.values(), "disc inside"):
            for v in lx.POS: x = scores(b, r); T += [b.assign(model=f"{q}-{lx.SHORT[v]}", test_condition=t, score=x if q == "A1" or same else scores(b, r)) for q in ("A1", "B1")]
    return pd.concat(T, ignore_index=True)


def test_part_3_contrasts(m):
    R, F = lx.part3(m.boot, "PAD", rows3(True), 200); c = [r for r in R if r["kind"] == "contrast"]; assert len(c) == 4 and all(r["estimate"] == r["lo95"] == r["hi95"] == 0 for r in c); a = {r["quantity"]: r["estimate"] for r in R if r["kind"] == "auroc"}; k = [r for r in R if r["kind"] == "cost"]; assert len(k) == 8 and all(np.isclose(r["estimate"], a[r["quantity"].split(":")[0] + "," + r["quantity"].split(":")[1].replace(" - unmodified", "")] - a[r["quantity"].split(":")[0] + ", unmodified"]) for r in k) and not any(r["kind"] == "primary" for r in R)


@pytest.mark.parametrize("bench", ["2018", "2019"])
def test_part_4_equal_classifiers_and_a_failed_setting(m, bench):
    r = np.random.default_rng(3); G = {}
    for b in base(ks=rt.SPLITS):
        k = int(b.split.iloc[0]); G[("N0 | new", k, 0)] = b.assign(score=scores(b, r))
        for c in lx.ALL_C:
            x = scores(b, r)
            for a in lx.ARMS4:
                if (a, c, k) != ("N1", 0.01, 3): G[(f"{a} | C={c:g}", k, 0)] = b.assign(score=x)
    R, F = lx.part4_small(bench, G, 200); q = [x for x in R if x["kind"] == "contrast"]; assert len(q) == 7 and all(x["estimate"] == x["lo95"] == x["hi95"] == 0 for x in q) and [x["quantity"] for x in R if "result" in x] == ["N1, C = 0.01"] and {x["source"] for x in R if x["C"] < .2} == {"A88"} and {x["source"] for x in R if x["C"] > .2} == {"A87"} and len(F) == 5 * 16 - 1


def test_unbiased_test(monkeypatch):
    monkeypatch.setattr(lx, "MIN_VALID", 200); b = base()[0]; r = np.random.default_rng(4); x = scores(b, r); d = lambda up: pd.concat([b.assign(model=a, score=x if a != "RW-all" or up is None else scores(b, r, up)) for a in ("N0", "N1", "RW-all")]); z = lx.part4_unbiased(d(None), 300)[0]; assert z["estimate"] == z["lo95"] == z["hi95"] == 0 and z["result"] == "includes 0" and "beside the main result" in z["wording"]; z = lx.part4_unbiased(d(4.0), 300)[0]; assert z["result"] == "above 0" and z["wording"] == "also on an unbiased test"


# ------------------------------------------------------------------ fits at small C, wording, constants
@pytest.mark.parametrize("arm", ["N1", "RW-all"])
def test_a87s_refit_works_below_its_grid(m, arm):
    r = np.random.default_rng(5); n = 240; y = (r.random(n) < .4).astype(int); A = np.stack([r.random(n) < np.where(y == 1, .8, .2), r.random(n) < .5], 1).astype(int); X = r.normal(size=(n, 4, 8)); X[:, :, 0] += .8 * y[:, None]; X[:, :, 1] += 2 * A[:, [0]]; R = dict(ids=np.arange(n).astype(str), y=y, nat=A, clean=lambda q: [X[q][:, j] for j in range(4)]); H = rt.refit(m, R, arm, [(0.0, c) for c in lx.SMALL_C + (3.0,)]); assert all(f is None for _, f, _ in H.values()); w = [np.abs(H[(0.0, c)][0]["W"][:-1]).sum() for c in lx.SMALL_C + (3.0,)]; assert w == sorted(w) and w[0] > 0


def test_wording():
    R = lambda i6, i7, o6, o7: [{"kind": "primary", "link": l, "position": v, "result": x} for l, v, x in (("60/40", "inside", i6), ("70/30", "inside", i7), ("60/40", "outside", o6), ("70/30", "outside", o7))]; a, n, b = "above 0", "includes 0", "below 0"; v = lx.verdict1(R(n, b, a, a)); assert v["inside"] == "Masking gave no benefit with the disc inside at weaker links either" and v["outside"] == "Masking also protected at weaker links" and not v["abstract and conclusions keep the limit to a strong link"]
    v = lx.verdict1(R(a, n, n, a)); assert v["inside"].startswith("At 60/40, masking helped slightly even with the disc on the lesion; ") and v["abstract and conclusions keep the limit to a strong link"] and v["outside"].startswith("no protection was shown at 60/40"); assert "worse" in lx.wording_w(70, "outside", b) and lx.result(.1, .2, 9_899).startswith("no verdict") and lx.result(-.1, .2, 10_000) == n


def test_registered_constants():
    t = (lx.DOC / "PROTOCOL.md").read_text(); assert "LASTCHK-20261224-v2" in t and "seed 20261224" in t and lx.SEED == mw.SEED == 20261224 and lx.LEVEL == 98.75 and lx.N_BOOT == 10_000 and lx.MIN_VALID == 9_900 and lx.SMALL_C == (0.01, 0.03, 0.1) and lx.ARMS4 == ("N1", "RW-all") and lx.PRIMARY == (60, 70) and lx.SETS3 == ("HIBA", "BCN20000", "PAD", "HAM10000") and len(lx_run.TASKS1) == 25 and len(lx_run.TASKS4) == 20
