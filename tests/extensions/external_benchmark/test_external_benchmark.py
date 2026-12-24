"""A85 on made-up data only."""
import io, json
import numpy as np, pandas as pd, pytest
from PIL import Image
import eb, eb_run as E; from eb import cm


@pytest.fixture(scope="module")
def m(): return E.R84.mods()


def fake(n=150, nv=80, w=12, seed=0):
    """A raw split with four whole-image blocks of width w, two artifact columns and a crop function of width 2w."""
    r = np.random.default_rng(seed); y = (r.random(n + nv) < .35).astype(int); ids = np.array([f"i{k}" for k in range(n + nv)]); nat = np.zeros((n + nv, 8), int); nat[:, 1] = (r.random(n + nv) < .2 + .5 * y); nat[:, 4] = r.random(n + nv) < .3
    F = {v: r.normal(size=(n + nv, 6, w)) + .5 * y[:, None, None] for v in eb.VIEWS}; g = lambda v, q: [F[v][np.asarray(q, int)][:, j] for j in range(4)]; e = np.zeros(0, int); pres = r.random(n + nv) < .5
    va = nat[n:].copy(); nat = nat.copy(); nat[n:] = 0
    return dict(split="fake", tr=np.arange(n), va=np.arange(n, n + nv), te=e, y=y, ids=ids, groups=ids, nat=nat, clean=lambda q: g("clean", q), disc=lambda q, v: g(v, q), pres_tr=pres[:n], pres_va=pres[n:], pres_te=e.astype(bool)), va, (lambda v, i: F[v][[int(q[1:]) for q in i]][:, 4:].reshape(len(i), -1))


def test_n0_is_pairhead_and_rw_is_a83(m):
    R, va, _ = fake(); y = R["y"][R["tr"]]; B = R["clean"](R["tr"])
    for w in (False, True):
        res, rep, get = eb.fit_plain(m, R, w, va); assert set(res["balanced"]) == {(0.0, c) for c in cm.CS}
        sw = eb.L.rw_all(m, R["nat"][R["tr"]], y)[0] if w else np.ones(len(y)); assert w == (not np.allclose(sw, 1))
        for C in (1.0, 30.0):
            if w: st, x = m.St._feat(B); h = m.X.PairHead(C); h.stats = st; h = eb.L.solve(m, h, x, y, sw)
            else: h = m.X.PairHead(C).fit(B, y, np.arange(len(y)), np.zeros(len(y), int))
            assert np.array_equal(cm.predict(m, get((0.0, C)), R["clean"](R["va"])), h.predict_proba(R["clean"](R["va"])))


def test_balanced_score_of_plain_arms_is_a84s(m):
    R, va, _ = fake(); res, _, get = eb.fit_plain(m, R, True, va); yv = R["y"][R["va"]]; wv, _ = cm.rake_labels(m, va, yv); V = cm.val_sets(m, R)
    for C in cm.CS: P = get((0.0, C)); a = np.mean([cm.auc(yv, cm.predict(m, P, V[v])[:, 1], wv) for v in eb.VIEWS]); assert abs(a - res["balanced"][(0.0, C)]) < 1e-9


def test_t5_and_t4_run_at_any_width(m):
    R, va, crop = fake()
    R6 = eb.with_crop(R, crop, 12); assert [b.shape[1] for b in R6["clean"](R["tr"])] == [12] * 6
    for q, arm in ((R6, "V3"), (R, "T4")): res, _, get = cm.fit_arm(m, q, arm, va, settings=((0.1, 1.0),)); p = cm.predict(m, get((0.1, 1.0)), q["clean"](q["va"])); assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


def test_with_crop_equals_a84_at_1024():
    r = np.random.default_rng(1); Z = r.normal(size=(5, 2048)); R = dict(ids=np.array(list("abcde")), clean=lambda q: [np.zeros((len(q), 3))] * 4, disc=lambda q, v: [np.ones((len(q), 3))] * 4); f = lambda v, i: Z[["abcde".index(k) for k in i]] + (v != "clean")
    a, b = cm.with_crop(R, f), eb.with_crop(R, f, 1024)
    for x, y in ((a["clean"]([1, 3]), b["clean"]([1, 3])), (a["disc"]([0], "inside"), b["disc"]([0], "inside"))): assert len(x) == len(y) == 6 and all(np.array_equal(p, q) for p, q in zip(x, y))


def test_lists_never_touch_the_label(monkeypatch, tmp_path):
    seen = []; real = pd.read_csv; monkeypatch.setattr(eb.pd, "read_csv", lambda *a, **k: (seen.append(k.get("usecols")), real(*a, **k))[1]); monkeypatch.setattr(eb, "LISTS", tmp_path); monkeypatch.setattr(eb, "RES", tmp_path)
    for c, (f, i, u, n) in eb.COLL.items(): p = tmp_path / f; p.parent.mkdir(exist_ok=True); pd.DataFrame({i: [f"x{k}" for k in range(n)], (u or "z"): "g", "label": 1}).to_csv(p, index=False); t = eb.test_list(c); assert list(t.columns) == ["image", "unit"] and len(t) == n
    assert all(s and "label" not in s for s in seen)
    with pytest.raises(AssertionError): eb.test_labels("PAD", ["x1"])
    (tmp_path / "scored").mkdir(); (tmp_path / "scored/PAD.started").write_text("now"); assert eb.test_labels("PAD", ["x1", "x0"]).tolist() == [1, 1]


def test_phash():
    r = np.random.default_rng(0); a = np.asarray(Image.fromarray(r.integers(0, 255, (12, 16, 3), np.uint8)).resize((640, 480), Image.BICUBIC)); f = io.BytesIO(); Image.fromarray(a).resize((400, 300)).save(f, "JPEG", quality=70); b = np.asarray(Image.open(f)); c = np.asarray(Image.fromarray(r.integers(0, 255, (12, 16, 3), np.uint8)).resize((640, 480), Image.BICUBIC))
    h = np.stack([eb.phash(q) for q in (a, b, c)]); D = eb.distances(h, h); assert D[0, 0] == 0 and D[0, 1] <= eb.HAMMING < D[0, 2]; assert D[0, 2] == (np.unpackbits(h[0]) != np.unpackbits(h[2])).sum()


def test_no_lesion_gives_the_whole_image():
    eb.sys.path.insert(0, str(eb.lc.REP / "arm_v3")); import armv7; a = np.random.default_rng(0).integers(0, 255, (60, 90, 3), np.uint8); assert np.array_equal(np.asarray(armv7.ring_zoom(a, np.zeros((224, 224)))), a)


def table(n=240, seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < .3).astype(int); d = pd.DataFrame({"image": [f"Derm7pt-D_{i:04d}" for i in range(n)], "unit": [f"u{i // 2}" for i in range(n)], "label": y, "near_duplicate": (r.random(n) < .1).astype(int)})
    for j, k in enumerate(E.MODELS): d[k] = 1 / (1 + np.exp(-(y * (j + 1) * .4 + r.normal(size=n))))
    return d


def test_draws_are_paired_and_by_unit():
    d = table(); d["b"] = d["a"] = d[E.MODELS[0]]; p, D = eb.draws(d, ["a", "b"], n=500); assert np.array_equal(D["a"], D["b"]) and p["a"] == pytest.approx(cm.auc(d.label, d.a)); W = E.poisson(d.unit.tolist(), eb.SEED, n=500); assert np.array_equal(W[:, 0], W[:, 1])
    a = [cm.auc(d.label, d.a, w) for w in W[:40]]; assert np.allclose(a, D["a"][:40])


def test_wording():
    r = lambda e, lo, ok=True: dict(estimate=e, lo=lo, ok=ok)
    assert eb.wording(r(.02, .01), r(.01, .001), True)[0].startswith("T5 exceeded") and "plain classifier" not in eb.wording(r(.02, .01), r(.01, .001), True)[0]
    assert "plain classifier" in eb.wording(r(.02, .01), r(.0, -.01), True)[0] and "plain classifier" not in eb.wording(r(.02, .01), r(.0, -.01), False)[0]
    assert eb.wording(r(.02, -.01), r(0, -1), True)[0] == "not separated from the best published mean" and eb.wording(r(-.02, -.03), r(0, -1), True)[0] == "below the best published mean"; assert eb.wording(r(.02, .01, False), r(0, 0), True)[0] == "no verdict"
    assert "not shown" in eb.wording(r(0, 0), r(.1, 0.0), True)[1]


def test_published_means():
    off = {k for k, v in eb.PUBLISHED.items() if abs(np.mean(v[:4]) - v[4]) > .0051}; assert off == {"DoPrompt"}          # its registered mean (82.06) is not the mean of its four values (82.28); kept as registered
    assert max(v[4] for v in eb.PUBLISHED.values()) == 85.77 == round(100 * eb.BEST, 2)


def test_statistics_end_to_end(monkeypatch, tmp_path):
    for n in ("RES", "PRED", "PRIV"): (tmp_path / n).mkdir(); monkeypatch.setattr(E, n, tmp_path / n)
    monkeypatch.setattr(E, "RAW", tmp_path / "PRIV/scores"); monkeypatch.setattr(eb, "N_BOOT", 300); monkeypatch.setattr(eb, "MIN_VALID", 290); (tmp_path / "PRIV/scores").mkdir(); flag = {}
    (tmp_path / "RES/choices.json").write_text(json.dumps({"classifiers": {k: {"choice": {"threshold": .4}} for k in E.MODELS}}))
    for j, c in enumerate(eb.COLL): t = table(200 + j, j); t["image"] = [f"PAT_{c}_{i}" for i in range(len(t))]; t["unit"] = [f"secret_{i // 2}" for i in range(len(t))]; flag[c] = t.image[:9].tolist(); t.drop(columns="near_duplicate").to_csv(tmp_path / f"PRIV/scores/{c}.csv.gz", index=False)
    (tmp_path / "PRIV/near_duplicates_flagged.json").write_text(json.dumps(flag)); monkeypatch.setattr(E.eb.draws, "__defaults__", (300, eb.SEED)); monkeypatch.setattr(E.poisson, "__defaults__", (300, 250)); E.publish(); assert not (tmp_path / "PRED/PH2.csv.gz").exists()
    for c in ("Derm7pt-D", "Derm7pt-C", "PAD"): t = pd.read_csv(tmp_path / f"PRED/{c}.csv.gz"); assert not t.astype(str).apply(lambda s: s.str.contains("PAT_|secret")).any().any() and t.near_duplicate.sum() == 9; q = pd.read_csv(tmp_path / f"PRIV/scores/{c}.csv.gz"); assert cm.auc(t.label, t["PD|T5"]) == pytest.approx(cm.auc(q.label, q["PD|T5"]))
    a, b, v, t = E.compute(); q = a[(a.kind == "auroc") & (a.images == "all images") & (a.quantity == "T5, PanDerm-L")].set_index("collection").estimate; assert q["Mean"] == pytest.approx(q[list(eb.COLL)].mean()); P = a[a.kind == "primary"]; assert P.estimate.iloc[0] == pytest.approx(q["Mean"] - .8577) and (P.level == 97.5).all()
    s = pd.read_csv(tmp_path / "PRIV/scores/PAD.csv.gz"); z = b[(b.collection == "PAD") & (b.classifier == "N0, PanDerm-L") & (b.threshold == "0.5")].set_index("measure").estimate; assert z["accuracy"] == pytest.approx(((s["PD|N0"] > .5) == (s.label == 1)).mean()); assert t.count("(published)") == 8
    c = compute2 = E.compute(); assert all(x.equals(y) if hasattr(x, "equals") else x == y for x, y in zip((a, b, v, t), c))
