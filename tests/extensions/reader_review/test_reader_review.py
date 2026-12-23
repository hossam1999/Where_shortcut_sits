"""A82: draw, order, licences, outlines, privacy (no private file is needed except where marked)."""
import numpy as np, pandas as pd, pytest
import rr
B = pytest.importorskip("rr_pdf", reason="PDF tools are not installed here"); import rr_check as C


def pool(n=60): return pd.DataFrame([{"image": f"{g}{y}{i}", "isic_id": f"ISIC_{k:03d}{y}{i:03d}", "group": g, "y": y} for k, g in enumerate(("hair inside", "hair outside", "no hair", "HIBA")) for y in (0, 1) for i in range(n)])


def test_draw_has_the_registered_cells_and_ignores_row_order():
    d = pool(); a, b = rr.sample(d, np.random.default_rng(rr.SEED)), rr.sample(d.sample(frac=1, random_state=0), np.random.default_rng(rr.SEED)); assert len(a) == 150 and list(a.isic_id) == list(b.isic_id) and {(g, y): n for (g, y), n in a.groupby(["group", "y"]).size().items()} == {(g, y): n for g, y, n in rr.CELLS}


def test_repeats_come_at_least_forty_items_later():
    rep = np.arange(0, 150, 15); o = rr.order(150, rep, np.random.default_rng(1)); assert len(o) == 160 and sorted(i for i, r in o if not r) == list(range(150)); f = {i: k for k, (i, r) in enumerate(o) if not r}; assert sorted(i for i, r in o if r) == list(rep) and all(k - f[i] >= 40 for k, (i, r) in enumerate(o) if r)


def test_only_the_three_licences(): assert rr.LICENCES == ("CC-0", "CC-BY", "CC-BY-NC") and not {"CC-BY-SA", "CC-BY-NC-ND", None} & set(rr.LICENCES)


@pytest.mark.parametrize("seed", range(4))
def test_outline_paths_give_the_mask_back(seed):
    r = np.random.default_rng(seed); m = r.random((224, 224)) < (.5 if seed else .02); m[60:120, 50:150] = True; m[80:90, 70:80] = False; assert np.array_equal(C.fill([[tuple(p) for p in L] for L in B.loops(m)]), m)


def test_width_and_resolution_rule():
    for w, h in ((600, 450), (1024, 1024), (1024, 576), (768, 1024), (1024, 680)): W = B.width_mm(w, h); im, W2 = B.drawn(np.zeros((h, w, 3), np.uint8)); assert W == W2 and 75 <= W <= 88 and im.size[0] <= w and im.size[0] / W * 25.4 >= 199.5 and W * h / w <= 100.6


def test_the_committed_reader_folder_holds_no_key():
    if not B.READER.exists(): pytest.skip("not built")
    assert {p.name for p in B.READER.iterdir()} == {"skin_photograph_review.pdf", "answer_sheet.csv", "READ_ME_FIRST.md"}; k = pd.read_csv(B.KEY / "key_do_not_send_to_reader.csv"); assert len(k) == 160 and k.item_number.is_unique and k.repeat_of_item.notna().sum() == 10 and k.image_id.nunique() == 150; q = k.dropna(subset=["repeat_of_item"]); f = k.set_index("item_number").image_id; assert all(f[int(r.repeat_of_item)] == r.image_id and r.item_number - r.repeat_of_item >= 40 for r in q.itertuples())
