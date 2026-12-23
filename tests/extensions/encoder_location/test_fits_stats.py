"""A81: selection never sees a test label, I = 0 for identical classifiers, signs, wording, view 0.  Synthetic features."""
import copy, json
import numpy as np, pandas as pd, pytest
import el as L, el_run as R
lc, H = L.lc, L.H


def disc(dim, n=260, seed=3):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); a, b = r.random(n) < np.where(y == 1, .9, .1), r.random(n) < np.where(y == 1, .1, .9); X = r.normal(size=(n, 2 * dim)); X[:, 0] += 1.5 * y; M = {"clean": X, "outside": X.copy(), "inside": X.copy()}; M["inside"][:, 1] += 6
    return lc.Feats({}, {k: v.astype(np.float16) for k, v in M.items()}, pd.DataFrame({"image": [f"ISIC_{i:07d}" for i in range(n)], "y": y, "group": [f"g{i // 2}" for i in range(n)], "fold": np.arange(n) // 2 % 5, "pres_corr": a, "pres_rev": b}))


@pytest.mark.parametrize("dim", (12, 768))
def test_shuffled_test_labels_and_missing_test_features_change_no_disc_setting(m, dim, monkeypatch):
    if dim == 768: monkeypatch.setattr(lc, "CS", (0.3, 3.0))
    F = disc(dim); k = 1; c, _ = R.select_disc(m, F, k); G = copy.deepcopy(F); te = lc.split_rows(F.fold, k)["test"]; G.y[te] = np.random.default_rng(0).permutation(G.y[te])
    for v in G.M: G.M[v][te] = np.nan
    assert R.select_disc(m, G, k)[0] == c and c["A1-in"]["status"] == "ok"
    h = lc.fit_a1(m, F, k, "inside", c["A1-in"]["alpha"], c["A1-in"]["C"]); assert h.dims == [2 * dim] and lc.sha_array(h.m.weights) == c["A1-in"]["weights_sha1"]


def test_disc_predictions_and_refit(m, monkeypatch):
    monkeypatch.setattr(lc, "CS", (0.3, 3.0)); F = disc(12); S = [{"fold": k, "choices": R.select_disc(m, F, k)[0]} for k in range(5)]; P = R.disc_predict(F, R.disc_heads(m, F, S)); assert len(P) == 6 * len(F.y); q = P[P.model == "A1-in"].pivot(index="image", columns="test_condition", values="score").loc[F.ids]; assert (q["disc inside"][~F.rev] == q["unmodified"][~F.rev]).all() and (q["disc inside"][F.rev] != q["unmodified"][F.rev]).all()
    bad = copy.deepcopy(S); bad[0]["choices"]["A1-in"]["weights_sha1"] = "0"
    with pytest.raises(AssertionError, match="refit differs"): R.disc_heads(m, F, bad)


def hair_sets(n=600, dim=40, seed=5):
    r = np.random.default_rng(seed); y = (r.random(n) < .4).astype(int); a = (r.random(n) < np.where(y == 1, .9, .1)).astype(int); ids = np.array([f"ISIC_{i:07d}" for i in range(n)]); F = r.normal(size=(n, 4, dim)); F[:, :, 0] += y[:, None]; F[:, :, 1] += 2 * a[:, None]; return pd.DataFrame({"image": ids, "y": y, "a": a}), H.Store({v: (ids, F.astype(np.float16)) for v in ("clean", "masked")})


def test_hair_selection_reads_training_and_validation_only(m, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "PRIV", tmp_path); e, st = hair_sets(); seen = []; w = st.w; st.w = lambda v, i: (seen.append((v, set(i))), w(v, i))[1]; tr, va, te = e[:300], e[300:450], e[450:]; c, _, s = R.select_hair(m, "DINO", 0, "inside", tr, va, st); assert set(c) == {"M0", "N0"} and all(c[a]["status"] == "ok" and c[a]["C"] in lc.CS for a in c)
    assert not any(i & set(te.image) for _, i in seen) and {v for v, _ in seen} == {"clean", "masked"} and s["M0"]["training_ids_sha256"] == lc.sha_text(tr.image); P = dict(np.load(R.head_file("DINO", 0, "inside", "M0"))); assert len(P["used"]) == 0


def scores(part, f): b = L.base(part); return b.assign(score=f(b))


def fast(monkeypatch, n=200): d = L.lc.analyse.__defaults__; monkeypatch.setattr(L.disc_draws, "__defaults__", (n,)); monkeypatch.setattr(L.hair_draws, "__defaults__", (n,)); return d


def test_identical_classifiers_have_no_interaction(m, monkeypatch):
    """Both training positions with the same scores: I is 0 in every draw."""
    fast(monkeypatch); r = lambda i: np.random.default_rng(int(i[5:12])).random(); b = scores("HIBA", lambda b: [r(i) * .5 + .3 * (c == "disc inside") * l for i, c, l in zip(b.image, b.test_condition, b.label)]); z = L.disc_draws(m.boot, b); assert z["contrast"]["I"] == 0 and (z["contrast_draws"]["I"] == 0).all() and z["contrast"]["loss A1-in"] != 0
    h = scores("hair", lambda b: [r(i) for i in b.image]); pt, D = L.hair_draws(h); q = L.hair_contrasts(lambda a, t, s: np.mean([D[(a, t, k, s)] for k in range(5)], 0)); assert (q["I = interaction of M0"] == 0).all() and (q["M0 - N0, hair inside"] == 0).all()


def test_signs(m, monkeypatch):
    """A classifier trained inside that fails only on discs inside gives I > 0; the mirrored one gives I < 0."""
    fast(monkeypatch); r = np.random.default_rng(0); g = lambda who: scores("HIBA", lambda b: np.clip(.5 + .2 * (b.label - .5) * np.where((b.model == who) & (b.test_condition == "disc inside"), -1, 1) + r.normal(0, .1, len(b)), 0, 1)); assert L.disc_draws(m.boot, g("A1-in"))["contrast"]["I"] > .3 > -.3 > L.disc_draws(m.boot, g("A1-out"))["contrast"]["I"]
    x = lambda a, t, s: {("M0", "inside", "rev_outside"): .8, ("M0", "inside", "rev_inside"): .5, ("M0", "outside", "rev_outside"): .7, ("N0", "outside", "rev_outside"): .4}.get((a, t, s), .6); c = L.hair_contrasts(x); assert np.isclose(c["I = interaction of M0"], .3 - .1) and np.isclose(c["M0 - N0, hair outside"], .3) and np.isclose(c["M0 - N0, hair inside"], -.1) and np.isclose(c["(M0 - N0) with hair outside minus (M0 - N0) with hair inside"], .4)


def test_wording_and_interval():
    r = lambda lo, hi, n=10000: {"lo9875": lo, "hi9875": hi, "n_valid": n}; assert L.result(r(.1, .2), "DL", "hair") == "The location effect also appeared with DermLIP PanDerm-B in ISIC 2019 (natural hair)" and "not confirmed" in L.result(r(0, .2), "DL", "HIBA") and "not confirmed" in L.result(r(-.1, .2), "DINO", "HIBA") and L.result(r(-.2, -.1), "DINO", "HIBA").startswith("With DINOv2-L, the interaction was reversed") and "no verdict" in L.result(r(.1, .2, 9899), "DL", "HIBA")
    d = np.arange(10001.); x = L.row("primary", "q", 1, d, True); assert np.isclose(x["lo9875"], 62.5) and np.isclose(x["hi9875"], 9937.5) and np.isclose(x["lo95"], 250)


def test_informative_rule():
    q = lambda lo: [{"kind": "auroc", "quantity": "A1-in, unmodified", "lo95": lo}, {"kind": "auroc", "quantity": "A1-out, unmodified", "lo95": .7}]; assert L.informative(q(.5), "HIBA") == ["A1-in, unmodified"] and L.informative(q(.51), "HIBA") == []


def test_hair_balanced_accuracy_equals_a80():
    """PanDerm-L's M0 and N0: same estimates and intervals as A80's committed table."""
    a = pd.read_csv(L.fo.RES / "binary/measures.csv"); a = a[(a.set == "A79") & a.model.isin(L.ARMS) & (a.threshold == "0.5") & (a.measure == "balanced_accuracy")]; w = {f"{r.model}, trained {r.train_condition[5:]}, {r.test_condition}": r for r in a.itertuples()}; g = L.hair_bacc(L.base("hair")); assert len(g) == len(w) == 20
    for r in g: assert np.allclose([r["estimate"], r["lo95"], r["hi95"]], [w[r["quantity"]].estimate, w[r["quantity"]].lo95, w[r["quantity"]].hi95], atol=1e-6)


def test_view_zero_is_the_untouched_image_and_equals_a_plain_pass(m):
    """The DINO step on a small random network; the real weights of both encoders are checked by el_prep.py views."""
    import sys; torch = m.torch; sys.path[:0] = [str(lc.REP / "v17"), str(lc.REP / "arm_v3")]; import v17feat as F17, armv3, el_prep as P
    class B(torch.nn.Module):
        def __init__(s): super().__init__(); s.l = torch.nn.Linear(8, 8)
        def forward(s, x): return x + torch.tanh(s.l(x)) + x.mean(1, keepdim=True)
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.p = torch.nn.Conv2d(3, 8, 56, 56); s.c = torch.nn.Parameter(torch.randn(1, 1, 8)); s.pos = torch.nn.Parameter(torch.randn(1, 17, 8)); s.blocks = torch.nn.ModuleList([B() for _ in range(4)]); s.norm = torch.nn.LayerNorm(8)
        def forward(s, x):
            x = torch.cat([s.c.expand(len(x), -1, -1), s.p(x).flatten(2).transpose(1, 2)], 1) + s.pos
            for b in s.blocks: x = b(x)
            return s.norm(x)[:, 0]
    n = Net().eval(); x = torch.randn(3, 3, 224, 224)
    with torch.inference_mode(): step = P.dino_step(torch, F17, n, (2, 3, 4)); z = step(x); assert z.shape == (3, 8, 4, 8) and torch.equal(armv3.D4[0](x), x) and torch.equal(F17.views(x)[:, 0], x) and torch.allclose(z[:, 0, 3], n(x), atol=1e-5) and torch.allclose(z[:, 5, 3], n(F17.views(x)[:, 5]), atol=1e-5) and not torch.allclose(z[:, 1, 3], z[:, 0, 3], atol=1e-3)


def test_a_test_is_scored_once(tmp_path):
    p = R.marker("HIBA", "DINO", tmp_path); R.A77.start(p)
    with pytest.raises(FileExistsError): R.A77.start(p)
