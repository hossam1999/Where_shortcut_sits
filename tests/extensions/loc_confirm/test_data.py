"""Protocol section 6: patient separation, exclusions, images, placement, assignment, module paths.  Synthetic data only."""
import json, sys
import numpy as np, pandas as pd, pytest
from PIL import Image
import lc
from conftest import synth


def tab(**kw):
    n = len(kw["image"]); d = {"y": [0] * n, "group": [f"p{i}" for i in range(n)], "image_type": ["dermoscopic"] * n, "sha256": [f"h{i}" for i in range(n)]}; d.update(kw); return pd.DataFrame(d)


def test_modules_come_from_the_expected_files(m):
    lc.check_modules("core", "run", "data", "stages", "ablate", "boot", "common", "probe", "vf", "wtss.synthetic")


def test_a_wrong_common_py_is_refused(m, monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, "common", types.SimpleNamespace(__file__=str(lc.ROOT / "scripts/round8/common.py")))
    with pytest.raises(ImportError, match="common"): lc.check_modules("common")


def test_patients_are_separate_and_every_image_is_tested_once(F):
    lc.assert_separate(F.fold, F.group); te = np.concatenate([lc.split_rows(F.fold, k)["test"] for k in range(5)]); assert sorted(te) == list(range(len(F.y)))
    for k in range(5): r = lc.split_rows(F.fold, k); assert set(F.fold[r["val"]]) == {(k + 1) % 5} and sum(map(len, r.values())) == len(F.y)


def test_a_crossing_patient_is_detected(F):
    f = F.fold.copy(); g = pd.Series(F.group).value_counts().index[0]; i = np.flatnonzero(F.group == g); f[i[0]] = (f[i[1]] + 1) % 5
    with pytest.raises(AssertionError, match="crosses"): lc.assert_separate(f, F.group)


def test_exclusions_in_order_with_counts():
    t = tab(image=[f"ISIC_{i:07d}.JPG" for i in range(1, 11)], y=[0, 1, 0, 0, 1, 1, 0, 1, 0, 0],
            image_type=["dermoscopic", "Dermoscopic", "clinical", "dermoscopic", "dermoscopic", "dermoscopic", "dermoscopic", "dermoscopic", "dermoscopic", None],
            sha256=["a", "b", "a", "c", "d", "d", "e", "e", "f", "g"], group=list("ABCDEFGHIJ"))
    d, c, types_ = lc.exclude(t, {"ISIC_0000004"}, {"ISIC_0000009"})
    assert d.image.str[5:12].astype(int).tolist() == [1, 2, 5]                       # 3, 10 type; 4, 9 earlier data; 7 / 8 same file, two labels; 6 a copy of 5
    assert [x["images"] for x in c] == [10, 10, 8, 6, 4, 3] and types_["(missing)"] == 1
    assert d.set_index("image").group["ISIC_0000005.JPG"] == "E" and c[1]["groups"] == 10 - 3      # A+C, E+F, G+H merged


def test_groups_merge_transitively():
    g = lc.merge_groups(["p1", "p2", "p2", "p3", "p4"], ["x", "x", "y", "y", "z"]); assert len(set(g[:4])) == 1 and g[4] == "p4"


def test_missing_image_type_above_20_percent_stops_the_dataset():
    with pytest.raises(ValueError, match="missing"): lc.exclude(tab(image=[f"ISIC_{i:07d}" for i in range(10)], image_type=[None] * 3 + ["dermoscopic"] * 7), set(), set())


def test_overlap_counts_use_the_isic_id():
    assert lc.overlap_counts(["ISIC_0000001.JPG", "ISIC_0000002_downsampled.jpg", "x.jpg"], {"ISIC_0000001"}, {"ISIC_0000001", "ISIC_0000002"}) == {"isic2018_t12": 1, "isic2019": 2}


def test_support_rule():
    d = pd.DataFrame({"fold": np.repeat(range(5), 20), "y": 1, "feasible": True}); assert lc.support(d) == ([20] * 5, True)
    d.loc[d.index[:6], "feasible"] = False; assert lc.support(d) == ([14, 20, 20, 20, 20], False)


@pytest.mark.parametrize("size,want", [((2000, 1000), (512, 1024)), ((1024, 700), (700, 1024)), ((300, 1500), (1024, 205))])
def test_one_decode_and_downscale_path(tmp_path, size, want):
    a = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8); p = tmp_path / "a.png"; Image.fromarray(a).save(p); x = lc.clean_image(p); assert x.shape == (*want, 3)
    if max(size) <= 1024: assert (x == a).all()
    else: assert (x == np.asarray(Image.fromarray(a).resize(want[::-1], Image.LANCZOS))).all()


def test_placement_and_empty_masks():
    z = np.zeros((224, 224), np.uint8); z[60:160, 60:160] = 1; r, ok = lc.place(z, "i"); assert ok and not r["empty_mask"] and r["ach_out"] <= 0.02 and r["ach_in"] >= 0.95
    for e in (np.zeros_like(z), np.ones_like(z)): r, ok = lc.place(e, "i"); assert r["empty_mask"] and not ok
    s = np.zeros_like(z); s[100:110, 100:110] = 1; assert not lc.place(s, "i")[1]


@pytest.mark.parametrize("shape", [(450, 600), (768, 1024), (1024, 683), (224, 224)])
def test_render_audit_expression(m, shape):
    """Black (P27.render) and neutral (p4.render_disc) discs change only the footprint, and share it exactly."""
    sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as P27; lc.check_modules("evaluate"); rg = np.random.default_rng(1); a = rg.integers(130, 255, (*shape, 3), np.uint8)
    for _ in range(25):
        xy = tuple(int(v) for v in rg.integers(0, 197, 2)); b, n = (lc.version(a, xy, v, P27.render, m.p4.render_disc, m.p4.MEAN_RGB) for v in ("inside", "neutral_inside")); fp = m.St.disc_footprint(a.shape, xy)
        assert ((b != a).any(2) == fp).all() and ((n != a).any(2) == fp).all() and (b[fp] == 0).all() and (n[fp] == m.p4.MEAN_RGB).all()
    from wtss.utils import MEAN_RGB; assert tuple(m.p4.MEAN_RGB) == tuple(MEAN_RGB)


def test_same_images_marked_at_both_positions(m, F):
    for k in range(5):
        r = lc.split_rows(F.fold, k)
        for rows, p in ((r["train"], F.corr[r["train"]]), (r["val"], F.corr[r["val"]]), (r["test"], F.rev[r["test"]])):
            c = F.masked("clean", rows)[4]; assert ((F.masked("inside", rows, p)[4] != c).any(1) == p).all()
            Fo = synth(m, effect_out=1.0); assert ((Fo.masked("outside", rows, p)[4] != Fo.masked("clean", rows)[4]).any(1) == p).all()
        S = m.St.a8_sets("x", raw=[lc.raw_split(F, k, True)])[0]; t = S["test"]; i, o, c = (np.concatenate(t[v][0], 1) for v in ("inside", "outside", "clean")); assert ((i != c).any(1) == t["inside"][4]).all() and ((o != c).any(1) == t["outside"][4]).all() and (t["inside"][4] == F.rev[r["test"]]).all()
    assert F.corr[F.y == 1].mean() > .8 and F.corr[F.y == 0].mean() < .2 and F.rev[F.y == 1].mean() < .2 and F.rev[F.y == 0].mean() > .8


def test_t4_erases_only_the_disc_flag(m, F):
    S = m.St.a8_sets("x", raw=[lc.raw_split(F, 0, False)])[0]; n = S["n_orig"]; assert (S["trip"][4] == np.repeat([0, 1, 1], n)[:, None]).all()


def test_groups_that_share_a_lesion_are_merged_transitively_and_no_id_links_nothing():
    g = lc.merge_lesions(["a", "b", "c", "d", "e", "e"], ["L1", "L1", None, float("nan"), "L2", "L1"]); assert len({g[0], g[1], g[4], g[5]}) == 1 and len({g[0], g[2], g[3]}) == 3


def test_lesion_crossing_counts_and_their_repair():
    r = np.random.default_rng(0); n = 400; d = pd.DataFrame({"image": [f"i{k}" for k in range(n)], "group": [f"p{k // 2}" for k in range(n)], "y": (r.random(n) < .3).astype(int), "lesion_id": [f"L{r.integers(0, 60)}" if k < 200 else None for k in range(n)]})
    d["fold"] = lc.make_folds(d.y.to_numpy(), d.group.to_numpy()); a = lc.crossing(d); assert a["images_with_lesion_id"] == 200 and a["lesion_ids_in_more_than_one_group"] >= a["lesion_ids_in_more_than_one_fold"] > 0
    d["group"] = lc.merge_lesions(d.group, d.lesion_id); d["fold"] = lc.make_folds(d.y.to_numpy(), d.group.to_numpy()); b = lc.crossing(d); assert b["lesion_ids_in_more_than_one_group"] == b["lesion_ids_in_more_than_one_fold"] == 0; lc.assert_separate(d.fold.to_numpy(), d.group.to_numpy())
    same = lc.merge_lesions(d.group, [None] * n); assert (same == d.group.to_numpy()).all()             # no lesion ID: nothing changes
