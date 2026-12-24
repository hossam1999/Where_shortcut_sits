"""A87, tests on made-up data (protocol section 6, step 2)."""
import numpy as np, pandas as pd, pytest
import rt; cm, L, N, lc = rt.cm, rt.L, rt.N, rt.lc


@pytest.fixture(scope="module")
def m(): q = lc.cpu_mods(); q.torch.set_num_threads(2); return q


def made_up(n=240, d=8, seed=0, crop=False, link=.85):
    """A raw split in memory: 4 (or 6) blocks, a weak diagnosis signal, two artifacts linked to the label."""
    g = np.random.default_rng(seed); y = (g.random(n) < .4).astype(int); A = np.stack([g.random(n) < np.where(y == 1, link, 1 - link), g.random(n) < np.where(y == 1, .3, .6)], 1).astype(int); K = 6 if crop else 4
    X = g.normal(size=(n, K, d)); X[:, :, 0] += .8 * y[:, None]; X[:, :, 1] += 2.0 * A[:, [0]]; Z = {"clean": X, "inside": X + .3 * g.normal(size=X.shape), "outside": X + .3 * g.normal(size=X.shape)}; e = np.zeros(0, int); get = lambda v, q: [Z[v][np.asarray(q, int)][:, j].copy() for j in range(K)]
    return dict(split="x", ids=np.array([f"i{j:04d}" for j in range(n)]), y=y, nat=A, tr=np.arange(n), va=e, te=e, groups=np.arange(n) // 2, clean=lambda q: get("clean", q), disc=lambda q, v: get(v, q), pres_tr=np.zeros(n, bool), pres_va=e.astype(bool), pres_te=e.astype(bool))


def test_folds_never_mix():
    R = made_up(); K = rt.folds(R["y"], R["groups"]); assert len(K) == 5
    for a, b in K: assert not set(a) & set(b) and not set(R["groups"][a]) & set(R["groups"][b]) and len(a) + len(b) == 240 and abs(R["y"][b].mean() - R["y"].mean()) < .08
    assert (np.sort(np.concatenate([b for _, b in K])) == np.arange(240)).all() and all((p[1] == q[1]).all() for p, q in zip(K, rt.folds(R["y"], R["groups"])))
    u = rt.folds(R["y"], np.arange(240)); s = [int(R["y"][b].sum()) for _, b in u]; assert max(s) - min(s) <= 1


def test_groups_join_lesions_and_identical_files():
    g = rt.lesion_groups(["a", "b", "c", "d", "e"], {"a": "L1", "b": "L1", "c": np.nan, "d": np.nan}, {"a": "1", "b": "2", "c": "2", "d": "3", "e": "4"}); assert g[0] == g[1] == g[2] and len(set(g)) == 3


@pytest.mark.parametrize("arm", ["N0", "N1", "RW-all", "T4", "T5"])
def test_held_out_rows_change_no_fit(m, arm):
    """The features of the held-out rows are replaced by other numbers: every fitted weight, map and scale stays the same."""
    R = made_up(crop=arm == "T5"); a, b = rt.folds(R["y"], R["groups"])[0]; seen = []; real = cm.fit_grid
    def spy(m_, x, *q, **k): seen.append(x.copy()); return real(m_, x, *q, **k)
    bad = {**R, "clean": lambda q: [z + 50 * np.isin(q, b)[:, None] * np.arange(z.shape[1]) for z in R["clean"](q)], "disc": lambda q, v: [z - 30 * np.isin(q, b)[:, None] * np.arange(z.shape[1]) for z in R["disc"](q, v)]}; f = rt.fit_triple if arm in rt.TRIPLE else rt.fit_single
    try: cm.fit_grid = spy; s0, _, r0 = f(m, rt.part(R, a, b), arm); s1, _, r1 = f(m, rt.part(bad, a, b), arm)
    finally: cm.fit_grid = real
    assert np.array_equal(seen[0], seen[1]) and r0["training_weights"] == r1["training_weights"] and r0["erased"] == r1["erased"] and s0 != s1


def test_equal_weights_give_n0(m):
    R = made_up(); old = L.rw_all; n0 = rt.refit(m, R, "N0", rt.SINGLE)
    try: L.rw_all = lambda m_, A, y: (np.ones(len(y)), None); e = rt.refit(m, R, "RW-all", rt.SINGLE)
    finally: L.rw_all = old
    assert all(np.array_equal(n0[s][0]["W"], e[s][0]["W"]) for s in rt.SINGLE); w = rt.refit(m, R, "RW-all", [(0.0, 3.0)])[(0.0, 3.0)][0]["W"]; assert not np.allclose(w, n0[(0.0, 3.0)][0]["W"], atol=1e-3)


@pytest.mark.parametrize("arm", ["N0", "N1"])
def test_refit_equals_the_frozen_classifier(m, arm):
    R = made_up(); v = np.arange(40); h, tf, _ = N.fit_n(m, {**R, "va": v}, arm, None)(3.0); P = N.pack(h, tf); q, bad, _ = rt.refit(m, R, arm, [(0.0, 3.0)])[(0.0, 3.0)]; assert bad is None and np.allclose(cm.predict(m, q, R["clean"](v))[:, 1], N.predict(m, P, R["clean"](v)), atol=1e-9)


def test_refit_of_rw_all_equals_the_frozen_classifier(m):
    R = made_up(); w, _ = L.rw_all(m, R["nat"], R["y"]); h = m.X.PairHead(3.0); h.stats, x = m.St._feat(R["clean"](R["tr"])); L.solve(m, h, x, R["y"], w); assert np.array_equal(h.W, rt.refit(m, R, "RW-all", [(0.0, 3.0)])[(0.0, 3.0)][0]["W"])


@pytest.mark.parametrize("arm", ["T4", "T5"])
def test_refit_of_copies_equals_a84(m, arm):
    R = made_up(crop=arm == "T5"); s = (0.1, 3.0); Z = {**R, "va": np.arange(40), "pres_va": np.ones(40, bool)}; _, _, get = cm.fit_arm(m, Z, rt.TRIPLE[arm], R["nat"][:40], settings=[s]); a, b = get(s), rt.refit(m, R, arm, [s])[s][0]; assert set(a) == set(b) and all(np.allclose(a[q], b[q], atol=1e-12) for q in a)


def test_grid_fit_equals_single_solver(m):
    """Cross-validation solves the settings side by side (A84), the refit one by one (A83): the same classifier."""
    R = made_up(); a = np.arange(240); _, _, r = rt.fit_single(m, rt.part(R, a, a), "RW-all"); w, _ = cm.rake_labels(m, R["nat"], R["y"])
    for s, (P, _, _) in rt.refit(m, R, "RW-all", rt.SINGLE).items(): z = cm.predict(m, P, R["clean"](a))[:, 1]; assert abs(cm.auc(R["y"], z, w) - r["grid"][f"0.0|{s[1]}"]["score"]) < 1e-4


def test_score_is_the_weighted_mean_over_folds_and_copies(m):
    R = made_up(crop=True); S, bad, rep = rt.cross_validate(m, R, "T5"); assert not bad and len(rep) == 5
    for s, v in S.items(): k = f"{s[0]}|{s[1]}"; assert np.isclose(v, np.mean([r["grid"][k]["score"] for r in rep])) and all(np.isclose(r["grid"][k]["score"], np.mean(list(r["grid"][k]["by_copy"].values()))) for r in rep)
    assert all(len({round(x, 12) for x in r["grid"]["1.0|3.0"]["by_copy"].values()}) > 1 for r in rep)            # every held-out image has its disc copies


def test_choice_and_failures(m):
    S = {(l, c): .8 for l in (.01, .1) for c in (1., 3.)}; assert rt.choose(m, S, {}) == (.01, 1.) and rt.choose(m, S, {(.01, 1.): "x"}) == (.01, 3.) and rt.choose(m, {**S, (.1, 3.): .9}, {}) == (.1, 3.) and rt.choose(m, S, dict.fromkeys(S, "x")) is None


def fake_traps(d, seed):
    """Training files that stay the same, test and validation files that depend on the seed."""
    g, h = np.random.default_rng(5), np.random.default_rng(seed); d.mkdir(exist_ok=True)
    for p, r, n, o in (("train", g, 200, 0), ("val", h, 60, 200), ("test", h, 60, 260)): y = (r.random(n) < .4).astype(int); q = pd.DataFrame({"image": [f"ISIC_{i:07d}.jpg" for i in range(o, o + n)], "label": y}); q[N.ARTS] = np.where(r.random((n, len(N.ARTS))) < .3 + .3 * y[:, None], .9, .1); q.to_csv(d / f"{p}_bias_1_1.csv", index=False)


def patched(monkeypatch, tmp_path, seed):
    X = np.random.default_rng(1).normal(size=(400, 4, 1024)).astype(np.float16); d = tmp_path / f"t{seed}"; fake_traps(d, seed); np.savez(tmp_path / "f.npz", keys=np.array([f"ISIC_{i:07d}" for i in range(400)]), F=X)
    monkeypatch.setattr(N, "TRAPS", d); monkeypatch.setattr(rt.Q, "n19_feasible", lambda b: {f"ISIC_{i:07d}" for i in range(400) if i % 9}); monkeypatch.setattr(rt, "files", lambda b, c: {"clean": [tmp_path / "f.npz"]}); monkeypatch.setattr(rt, "file_hashes", lambda: {"2019": {}}); monkeypatch.setattr(N, "lesions", lambda: {f"ISIC_{i:07d}": f"L{i // 3}" for i in range(400)})


def test_shuffled_test_labels_change_no_setting_and_no_test_file_is_opened(m, monkeypatch, tmp_path):
    out = []
    for seed in (11, 12):
        patched(monkeypatch, tmp_path, seed); opened = []; real = pd.read_csv; monkeypatch.setattr(pd, "read_csv", lambda p, *a, **k: (opened.append(str(p)), real(p, *a, **k))[1]); rt.guard(True)
        try: R = rt.load("2019", 1); S, bad, rep = rt.cross_validate(m, R, "RW-all"); out.append((rt.choose(m, S, bad), S, rep[0]["held_out_sha256"]))
        finally: rt.guard(False); monkeypatch.setattr(pd, "read_csv", real)
        assert opened and all("train_bias_1_1" in p for p in opened) and len(R["te"]) == len(R["va"]) == 0 and max(int(i[5:]) for i in R["ids"]) < 200
    assert out[0] == out[1]


def test_the_guard_refuses_validation_test_and_prediction_files(tmp_path):
    names = ["split1_val.csv", "split3_test.csv", "val_bias_1_2.csv", "test_bias_1_2.csv", "presence.pkl", "cpt_predictions.csv.gz"]; ok = ["split1_train.csv", "train_bias_1_2.csv", "table.csv"]
    for f in names + ok: (tmp_path / f).write_text("x")
    rt.guard(True)
    try:
        for f in names:
            with pytest.raises(PermissionError): open(tmp_path / f)
        with pytest.raises(PermissionError): np.load(tmp_path / "presence.pkl", allow_pickle=True)
        for f in ok: open(tmp_path / f).close()
    finally: rt.guard(False)
    open(tmp_path / names[0]).close()


def frames(bench, n=300, seed=3):
    """Made-up predictions: T5 and RW-all are good, N1 is worse."""
    g = np.random.default_rng(seed); G = {}; pool = np.array([f"ISIC_{i:07d}" for i in range(900)])
    for k in rt.SPLITS:
        im = g.choice(pool, n, replace=False); y = (g.random(n) < .3).astype(int); names = [f"{a} | new" for a in rt.ARMS[bench]] + [f"{a} | C={c:g}" for a in rt.EVERY for c in rt.CS] + ["N1 | old"] + (["CPT | old"] if bench == "2018" else [])
        for a in names:
            for s in ((0, 1, 2) if a.startswith("CPT") else (0,)): G[(a, k, s)] = pd.DataFrame({"image": im, "label": y, "score": y * {"RW-": 2., "T5 ": 2.}.get(a[:3], .7) + g.normal(size=n), "group": [int(i[5:]) // 2 for i in im]})
    return G


def test_estimates_intervals_and_wording():
    from sklearn.metrics import roc_auc_score
    R = []
    for b, f in (("2018", rt.draws_2018), ("2019", rt.draws_2019)):
        G = frames(b); pt, D = f(G, n=400); R += rt.rows(b, pt, D); au = lambda a: np.mean([np.mean([roc_auc_score(G[q].label, G[q].score) for q in G if q[:2] == (a, k)]) for k in rt.SPLITS]); r = next(r for r in R if r["benchmark"] == rt.BENCH[b] and r["kind"] == "primary"); assert np.isclose(r["estimate"], au("RW-all | new") - au("N1 | new")) and r["lo9833"] < r["lo95"] < r["estimate"] < r["hi95"] < r["hi9833"]
        if b == "2018": q = next(r for r in R if r["quantity"] == "T4 - CPT"); assert np.isclose(q["estimate"], au("T4 | new") - au("CPT | old"))
        assert sum(r["kind"] == "every C" and r["benchmark"] == rt.BENCH[b] for r in R) == 10
    assert sum(r["kind"] == "primary" for r in R) == 3 and all(r["label"] == "*" for r in R)
    def w(a, b, c, lo=.1, hi=.2):
        Z = [dict(r) for r in R]
        for r in Z:
            if r["kind"] == "primary": r["result"] = {"P1": a, "P2": b, "P3": c}[r["quantity"][:2]]
            if r["quantity"] == "T4 - CPT": r["lo95"], r["hi95"] = lo, hi
        return rt.verdict(Z)
    u, z, d = "above 0", "includes 0", "below 0"; assert w(u, u, u)["wording P1 and P2"].startswith("Reweighting did better than erasure in both") and "kept only for ISIC 2019" in w(z, u, u)["wording P1 and P2"] and "Erasure did better in ISIC 2018" in w(d, u, u)["wording P1 and P2"] and "withdrawn" in w(d, u, u)["wording P1 and P2"] and "neither" in w(z, z, u)["wording P1 and P2"]
    assert "is kept" in w(u, u, u)["wording P3"] and "depended on the choice" in w(u, u, z)["wording P3"] and w(u, u, z, -.1, .1)["wording T4 - CPT"].startswith("no lead over CPT")


def test_identical_classifiers_give_zero():
    G = frames("2018"); [G.update({("RW-all | new", k, 0): G[("N1 | new", k, 0)]}) for k in rt.SPLITS]; pt, D = rt.draws_2018(G, n=200); r = rt.rows("2018", pt, D)[0]; assert r["estimate"] == r["lo9833"] == r["hi9833"] == 0 and r["result"] != "above 0"
