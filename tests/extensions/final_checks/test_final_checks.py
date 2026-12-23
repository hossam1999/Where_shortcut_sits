"""A83, protocol section 7 step 2, on made-up data: raking; equal weights give N0 / M0 back; identical classifiers give 0; shuffled test labels change no setting."""
import copy
import numpy as np, pandas as pd, pytest
import fc as L, fc_run as R
lc, H, N, el = L.lc, L.H, L.N, L.el


def table(n=1200, seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); A = np.column_stack([(r.random(n) < np.where(y == 1, p, q)) for p, q in ((.8, .2), (.3, .7), (.5, .45), (.002, .001))]).astype(int); return y, A


def test_raking_reaches_the_margins_and_keeps_label_totals(m):
    y, A = table(); A[:, 3] = 0; A[np.flatnonzero(y == 1)[:2], 3] = 1; w, info = L.rw_all(m, A, y); assert info["artifacts"] == [0, 1, 2]                 # two images only: left out
    for c in (0, 1):
        assert np.isclose(w[y == c].sum(), (y == c).sum())
        for j in range(3): assert abs(np.average(A[y == c, j], weights=w[y == c]) - A[:, j].mean()) < 2e-6
    assert info["label 0"]["rounds"] <= 200 and w.max() <= 20 + 1e-9


def test_raking_by_hand():
    c = np.array([0, 0, 0, 1]); w, r, e = L.rake([(c, [.5, .5])], 0, 20); assert np.allclose(w, [2 / 3] * 3 + [2]) and e < 1e-9
    w, r, e = L.rake([(c, [.75, .25])], 0, 20); assert (w == 1).all() and r == 0
    w, r, e = L.rake([(np.array([0] * 99 + [1]), [.5, .5])], .1, 10); assert r == 200 and e > .3 and np.isclose(w.max(), 10) and np.isclose(w.mean(), 1)                                   # the cut holds, the rest is reported
    w, _, e = L.rake([(c, [.25, .25, .5])], 0, 20); assert np.allclose(w, [2 / 3] * 3 + [2]) and e < 1e-9                                          # a category without images is left out


def test_group_weights_and_cut():
    g = np.array([0] * 50 + [1] * 30 + [2] * 15 + [3] * 5); w = L.equal_groups(g); assert np.allclose(np.bincount(g, w), 25) and np.isclose(w.mean(), 1); i = L.cut_groups(g); assert (np.bincount(g[i]) == 5).all() and (np.diff(i) > 0).all() and np.array_equal(i, L.cut_groups(g))
    with pytest.raises(ValueError): L.equal_groups(np.array([0, 1, 2]))
    assert np.isclose(L.ess(np.ones(7)), 7) and np.isclose(L.ess([1, 0, 0]), 1)


def blocks(n=400, d=12, seed=1):
    r = np.random.default_rng(seed); y, A = table(n, seed); B = [r.normal(size=(n, d)) for _ in range(4)]; B[0][:, 0] += y; B[1][:, 0] += 2 * A[:, 1]; return B, y, A


def raw(B, y, A, nv=120, shuffle=False):
    n = len(y) - nv; e = np.zeros(0, int); nat = np.zeros_like(A); nat[:n] = A[:n]; return dict(tr=np.arange(n), va=np.arange(n, n + nv), te=e, y=y, ids=np.array([f"i{k}" for k in range(len(y))]), nat=nat, clean=lambda q: [b[q] for b in B])


def test_equal_weights_give_n0_back(m):
    """Same C, same validation score, same weights bit for bit as A77's select_n (N0 and M0 are this code on two views)."""
    B, y, A = blocks(); q = raw(B, y, A); c, _, (h, _) = N.select_n(m, q, "N0"); tr, va = q["tr"], q["va"]; c2, _, h2 = L.select_weighted(m, q["clean"](tr), y[tr], np.ones(len(tr)), q["clean"](va), y[va], np.ones(len(va))); assert c2["C"] == c["C"] and c2["val_auroc"] == c["val_auroc"] and np.array_equal(h.W, h2.W)


def test_weights_act_as_copies(m):
    """Weight 2 for an image equals having it twice (same standardisation)."""
    B, y, _ = blocks(200); st, x = m.St._feat(B); none = np.zeros((0, 3), int); w = np.where(np.arange(200) < 50, 2., 1.); k = np.r_[np.arange(200), np.arange(50)]; a = m.X.PairHead(1.0); a.stats = st; b = m.X.PairHead(1.0); b.stats = st; L.solve(m, a, x, y, w / w.mean()); L.solve(m, b, x[k], y[k], np.ones(250)); p = a.W.ravel()
    f, g = a.objective(p, x, y, w / w.mean(), none, 200); a.C = 1.0; b.C = 1.0; f2, g2 = b.objective(p, x[k], y[k], np.ones(250), none, 250); reg = float((a.W[:-1] ** 2).sum()); assert a.converged and b.converged and np.isclose(f - reg / 400, f2 - reg / 500)


def test_baselines_run_and_dro_raises_the_worst_group(m):
    B, y, A = blocks(900); q = raw(B, y, A, 300); n0 = N.pack(N.select_n(m, q, "N0")[2][0], lambda z: z); hv = A[q["va"], 1]
    for n in L.BASELINES: c, g, h = L.fit_baseline(m, n, q, hv, n0); assert c["status"] == "ok" and c["C"] in L.CS and len(g) == 5 and h.used == []
    c, _, h = L.fit_baseline(m, "DRO-hair", q, hv, n0); assert np.isclose(sum(c["dro_group_weights"]), 1) and np.argmax(c["dro_group_weights"]) == np.argmax(c["dro_group_loss"]) and h.converged
    with pytest.raises(ValueError, match="fewer than the five folds"): L.select_llr(m, n0, [b[-20:] for b in B], np.array([0, 0, 0, 1] * 5), np.array([0, 1, 1, 0] * 2 + [0, 1, 1, 1] * 3))


def disc(n=260, d=10, seed=3):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); X = r.normal(size=(n, 2 * d)); X[:, 0] += 1.5 * y; M = {"clean": X, "outside": X.copy(), "inside": X.copy()}; M["inside"][:, 1] += 6; return {k: v.astype(np.float16) for k, v in M.items()}, pd.DataFrame({"image": [f"ISIC_{i:07d}" for i in range(n)], "y": y, "group": [f"g{i // 2}" for i in range(n)], "fold": np.arange(n) // 2 % 5})


def test_links_share_one_random_number_and_90_10_is_a74():
    from wtss.synthetic import presence_vector
    _, d = disc(3000); i, y = d.image.tolist(), d.y.to_numpy(); P = {l: L.assign(i, y, l, 0) for l in L.LINKS}; assert (P[90] == presence_vector(i, y.tolist(), 0, "train_corr")).all() and not (L.assign(i, y, 90, 1) == P[90]).all()
    for l in L.LINKS: assert abs(P[l][y == 1].mean() - l / 100) < .04 and abs(P[l][y == 0].mean() - 1 + l / 100) < .04
    for a, b in zip(L.LINKS, L.LINKS[1:]): assert (P[a] <= P[b])[y == 1].all() and (P[a] >= P[b])[y == 0].all()


def test_shuffled_test_labels_change_no_disc_setting(m, monkeypatch):
    monkeypatch.setattr(lc, "CS", (0.3, 3.0)); M, d = disc(); F = L.link_feats(M, d, 70, 2); c, _ = R.select_discs(m, F, [1], ("B1-in", "B1-out")); G = copy.deepcopy(F); te = lc.split_rows(F.fold, 1)["test"]; G.y[te] = np.random.default_rng(0).permutation(G.y[te])
    for v in G.M: G.M[v][te] = np.nan
    assert R.select_discs(m, G, [1], ("B1-in", "B1-out"))[0] == c; H_ = R.refit(m, F, c); P = R.disc_scores(F, H_, ("outside", "inside")); assert len(P) == 4 * len(te) and set(P.model) == {"B1-in", "B1-out"}


def test_no_test_row_is_handed_to_the_trap_or_hair_selection():
    import inspect
    assert "len(R[\"te\"]) == 0" in inspect.getsource(L.fit_baseline) and "TEST_SETS" not in inspect.getsource(R.select)


def fake(f): b = el.base("HIBA"); return b.assign(score=f(b))


def test_identical_classifiers_give_zero(m, monkeypatch):
    monkeypatch.setattr(el.disc_draws, "__defaults__", (200,)); r = lambda i: np.random.default_rng(int(i[5:12])).random(); a = fake(lambda b: [r(i) * .5 + .3 * (c == "disc inside") * l for i, c, l in zip(b.image, b.test_condition, b.label)]); d = pd.concat([a, a.assign(model=a.model.str.replace("A1", "B1"))], ignore_index=True); X, _ = L.part1(m.boot, d, set(sorted(set(a.image))[::2])); z = {(q["test_images"], q["quantity"]): q for q in X}
    for (t, q), v in z.items():
        if q.startswith(("C1", "C2", "I")): assert v["estimate"] == 0 == v["lo95"] == v["hi95"]
    assert z[("all test images", "loss of B1-in")]["estimate"] != 0
    b = R.base3("2018"); n0 = b[b.model == "N0"]; rows = L.part3_2018(pd.concat([b] + [n0.assign(model=q) for q in L.BASELINES]), 256); q = {x["quantity"]: x for x in rows}; assert q["RW-all - N0, mean of five splits"]["estimate"] == 0 == q["RW-all - N0, mean of five splits"]["hi95"] and q["N1, mean of five splits"]["n_valid"] == 256


def test_seed_zero_at_90_10_must_equal_a74(m, monkeypatch):
    monkeypatch.setattr(el.disc_draws, "__defaults__", (100,)); b = el.base("HIBA"); b = b[b.test_condition != "unmodified"]; X, _ = L.part2(m.boot, {(l, s): b for l in L.LINKS for s in L.SEEDS}); assert X[0]["kind"] == "primary" and abs(X[0]["estimate"] - L.A74I) < 1e-9 and X[0]["sd_over_seeds"] < 1e-12
    with pytest.raises(AssertionError, match="stop"): L.part2(m.boot, {(l, s): b.assign(score=1 - b.score) for l in L.LINKS for s in L.SEEDS})


def test_weighted_bootstrap_with_equal_weights_is_a77s():
    import n19_run as A77
    r = np.random.default_rng(0); im = tuple(f"i{k}" for k in range(300)); u = {i: f"g{k // 2:04d}" for k, i in enumerate(im)}; y = r.integers(0, 2, 300); s = {k: r.normal(size=300) + y for k in "ab"}; p, D, _ = A77.Boot(u, 600, 7).run({k: (im, y, v) for k, v in s.items()}); q, E = L.boot_weighted(u, {k: (im, y, v, np.ones(300)) for k, v in s.items()}, 600, 7); assert all(np.isclose(p[k], q[k]) and np.allclose(D[k], E[k], equal_nan=True) for k in "ab")
    w = r.integers(1, 4, 300); i = np.repeat(np.arange(300), w); assert np.isclose(L.boot_weighted(u, {"a": (im, y, s["a"], w)}, 5, 7)[0]["a"], L.bin_auc(y[i], s["a"][i]))


def hair_set(n=1500, seed=2):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); a = (r.random(n) < np.where(y == 1, .7, .3)).astype(int); im = [f"ISIC_{k:07d}" for k in range(n)]; e = pd.DataFrame({"image": im, "y": y, "a": a, "stratum": [f"{s}|{b}" for s, b in zip(r.choice(["BCN", "HAM"], n), r.integers(0, 3, n))]})
    demo = pd.DataFrame({"image": im, "age": np.where(r.random(n) < .2 + .4 * a, 2, r.integers(0, 4, n)), "sex": r.integers(0, 2, n), "site": np.where(r.random(n) < .3 + .3 * a, 1, r.integers(0, 5, n))}); return e, demo


def test_balance_weights_and_rule():
    e, demo = hair_set(); X = L.covariates(e, demo); w, info = L.balance_weights(e, X); d = L.differences(e, X, w); assert d.before.abs().max() > .3 and d.after.abs().max() < .02 and w.min() >= .1 - 1e-9 and w.max() <= 10 + 1e-9
    for c in (0, 1): i = (e.y == c).to_numpy(); assert np.isclose(np.average(e.a[i], weights=w[i]), e.a[i].mean()) and np.isclose(w[i].sum(), i.sum())
    ok = {"train_inside": (e, w, d), "rev_inside": (e, w, d)}; assert L.balance_rule(ok) == []; bad = L.balance_rule({**ok, "rev_outside": (e, np.r_[np.full(10, 100.), np.full(len(e) - 10, .01)], L.differences(e, X, np.ones(len(e))))}); assert any("difference" in b for b in bad) and any("effective" in b for b in bad)
    q = demo.assign(age=np.where(e.a == 1, demo.age, np.minimum(demo.age, 2))); X = L.covariates(e, q); assert L.differences(e, X, L.balance_weights(e, X)[0]).after.abs().max() > .15                 # a category that only one side has cannot be balanced, and the rule sees it
    assert len(L.balance_rule({"rev_inside": (e[:30].assign(y=0), np.ones(30), d)})) == 1


def test_part_4_with_equal_weights_gives_a79_back(monkeypatch):
    """The committed predictions of A79 with weight 1 give the committed interaction; the draws alone give the same intervals."""
    d = el.base("hair"); d = d[~d.test_condition.str.startswith("unmodified")].reset_index(drop=True); C, _ = el.hair_frames(d); w = {(q[2], q[3]): pd.Series(1.0, index=list(c[0])) for q, c in C.items()}; X, F, D = L.part4({"PD": d}, w, [0, 1], 300); assert abs(X[0]["estimate"] - 0.5067341085661022) < 1e-9 and X[0]["result"].startswith("No verdict: 2 of 5") and len({(x["encoder"], x["quantity"]) for x in X}) == len(X)
    monkeypatch.setattr(L, "ENCODERS", ("PD",)); Z = {(r["quantity"]): r for r in L.from_draws(D)}; assert len(Z) >= 8
    for x in X:
        q = x["quantity"].replace("C5: ", "")
        if q in Z: assert np.isclose(x["estimate"], Z[q]["estimate"]) and np.isclose(x["lo95"], Z[q]["lo95"]) and np.isclose(x["hi95"], Z[q]["hi95"])


def test_codes():
    q = pd.DataFrame({"isic_id": ["a", "b", "c", "d"], "age_approx": [35, 40, 60, None], "sex": ["male", None, "female", "male"], "anatom_site_1": ["Trunk", "Head and neck", None, "Anogenital region"]}); d = L.demographics(q, ["a", "b", "c", "d", "e"]); assert d.age.tolist() == [0, 1, 2, 3, 3] and d.sex.tolist() == [1, 2, 0, 1, 2] and d.site.tolist() == [1, 0, 4, 4, 4]


def test_wording_and_level():
    r = lambda lo, hi, n=10_000: {"lo9917": lo, "hi9917": hi, "n_valid": n}; assert np.isclose(L.LEVEL, 99.1666667) and L.wording("C2", r(.1, .2)).endswith("still helped") and "no benefit" in L.wording("C2", r(-.1, .2)) and "worse" in L.wording("C2", r(-.2, -.1)) and "not shown" in L.wording("C3", r(0, .1)) and "ISIC 2019" in L.wording("C4b", r(.1, .2)) and L.wording("C5", r(.1, .2), 2).startswith("No verdict") and "remained" in L.wording("C5", r(.1, .2), 1) and "too few" in L.wording("C1", r(.1, .2, 9899))
