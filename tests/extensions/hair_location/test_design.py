"""A79: groups, folds, sampling, training-set construction (synthetic data)."""
import numpy as np, pandas as pd, pytest
import hl as H


def cohort(n=6000, seed=0):
    r = np.random.default_rng(seed); y = (r.random(n) < .25).astype(int); hair = r.choice(["free", "inside", "outside"], n, p=[.35, .4, .25]); area = np.clip(np.where(hair == "inside", r.beta(4, 4, n), np.where(hair == "outside", r.beta(1.5, 12, n), r.beta(1.5, 4, n))), .001, .99)
    les = [None if r.random() < .15 else f"HAM_{r.integers(0, n // 2)}" for _ in range(n)]; d = pd.DataFrame({"image": [f"ISIC_{i:07d}" for i in range(n)], "y": y, "hair": hair, "area": area, "lesion": les, "source": r.choice(["HAM", "BCN", "MSK"], n), "corner": r.random(n) < .3, "sha256": [f"s{i}" for i in range(n)]})
    d.loc[1, "sha256"] = "s0"; d["group"] = H.lesion_groups(d); d["fold"] = H.folds(d.y.to_numpy(), d.group.to_numpy()); return d


D = cohort(); E = H.main_design(D); E2 = H.source_design(D)


def test_hair_groups_at_the_thresholds():
    g = H.hair_group; assert [g(0, 0), g(.00099, 1), g(.001, 1), g(.0049, 1), g(.005, .5), g(.005, .4999), g(.005, .1), g(.005, .0999)] == ["free", "free", "unused", "unused", "inside", "unused", "unused", "outside"]


def test_sources(): assert [H.source("ISIC_1_downsampled", "HAM_1"), H.source("ISIC_1", "HAM_1"), H.source("ISIC_1", "MSK4_9"), H.source("ISIC_1", np.nan)] == ["MSK", "HAM", "MSK", "other"]


def test_groups_never_cross_folds_and_identical_files_are_merged():
    assert (D.groupby("group").fold.nunique() == 1).all() and D.group[0] == D.group[1]; q = D[D.lesion.notna()]; assert (q.groupby("lesion").fold.nunique() == 1).all()
    H.check_design(E, D); H.check_design(E2, D); bad = D.copy(); i = E[(0, "train_inside")].image[0]; j = E[(0, "rev_inside")].image[0]; bad.loc[bad.image == i, "group"] = bad.group[bad.image == j].iloc[0]
    with pytest.raises(AssertionError): H.check_design(E, bad)


def test_hair_rates_in_every_stratum_and_label():
    for (k, s), e in E.items():
        if s == "clean": assert (e.a == 0).all(); continue
        p1, p0 = H.RATES[s.split("_")[0]]
        for (q, y), g in e.groupby(["stratum", "y"]): assert abs(g.a.sum() - (p1 if y else p0) * len(g)) <= 1 + 1e-9, (k, s, q, y)
        for y, p in ((1, p1), (0, p0)): assert abs(e.a[e.y == y].mean() - p) < .06


def test_training_sets_have_equal_sizes_and_both_labels():
    for X in (E, E2):
        for k in range(5): a, b = (X[(k, f"train_{t}")] for t in H.POSITIONS); assert (a.y == 1).sum() == (b.y == 1).sum() > 20 and (a.y == 0).sum() == (b.y == 0).sum() > 20


def test_size_balance_after_sampling():
    b = H.balance(E, D); assert (b.before.abs() > .4).any() and b[["train", "rev"]].abs().to_numpy().max() < .35 and (b.train.abs() < b.before.abs()).sum() >= 3


def test_largest_remainder():
    r = np.random.default_rng(1)
    for _ in range(200): n = r.integers(1, 30, 6); t = int(r.integers(1, n.sum() + 1)); m = H.largest_remainder(n * t / n.sum(), t, 0 * n, n); assert m.sum() == t and (m >= 0).all() and (m <= n).all() and (np.abs(m - n * t / n.sum()) <= 1 + 1e-9).all()


def test_second_design_uses_the_registered_function():
    q = pd.DataFrame({"image_id": D.image, "y": D.y, "source": D.source, "fold": D.fold, "group_A": D.hair.map({"free": "free", "inside": "trapA", "outside": "trapB"})}); O = H.I19.build_trap_envs(q)
    for k in range(5): assert list(E2[(k, "train_inside")].image) == list(O[("trapA", k, "train_corr")].image_id) and list(E2[(k, "rev_outside")].image) == list(O[("trapB", k, "test_rev")].image_id) and list(E2[(k, "val_inside")].image) == list(O[("trapA", (k + 1) % 5, "test_corr")].image_id)


def test_support_rule():
    s = H.support(E); assert set(s.fold) == set(range(5)); X = {k: v.copy() for k, v in E.items()}; X[(2, "rev_outside")] = X[(2, "rev_outside")][lambda e: e.y == 0]; assert not H.support(X).ok[2]


def store(ids, seed=0):
    r = np.random.default_rng(seed); return H.Store({v: (np.array(ids), r.normal(size=(len(ids), 4, 1024)).astype(np.float16)) for v in ("clean", "masked") + H.POSITIONS})


def test_raw_has_no_test_rows_no_validation_flags_and_reads_the_right_view():
    tr, va = E[(0, "train_inside")], E[(0, "val_inside")]; st = store(sorted(set(tr.image) | set(va.image))); R = H.raw(tr, va, st, "x"); n = len(tr); assert len(R["te"]) == 0 and len(R["ids"]) == n + len(va) and (R["nat"][:n, 0] == tr.a).all() and (R["nat"][n:] == 0).all()
    M = H.raw(tr, va, st, "x", view="masked"); assert np.array_equal(M["clean"]([0, 1])[2], st.w("masked", R["ids"][:2])[2]) and np.array_equal(R["clean"]([0, 1])[2], st.w("clean", R["ids"][:2])[2]) and not np.array_equal(M["clean"]([0])[0], R["clean"]([0])[0])
    f = set(tr.image[::2]) | set(va.image); T = H.raw(tr, va, st, "x", feasible=f); assert len(T["tr"]) == len(tr.image[::2]) and (T["nat"][:len(T["tr"]), 0] == tr.a.to_numpy()[::2]).all()
    with pytest.raises(KeyError): st.w("clean", [E[(0, "rev_inside")].image[0]])


def test_masked_image_keeps_the_lesion_and_fills_the_rest():
    H.lc.cpu_mods(); import sys; sys.path.insert(0, str(H.lc.REP / "arm_v3")); import armv3; from wtss.utils import MEAN_RGB; x = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8); m = np.zeros((224, 224), np.uint8); m[60:120, 80:160] = 1; b = armv3.mask_image(x, m); s = (b == x).all(2); assert s[90:150, 150:280].all() and (b[:70] == np.asarray(MEAN_RGB, np.uint8)).all()
