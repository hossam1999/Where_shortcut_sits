"""Location-test data-quality diagnostic (author request 2026-12-17; no refit, no rescoring, no marker touched).
Per disc image of the HAM (hamloc.py), PAD (E5, P27 / v8conf) and BCN (E2, v7l_p1 feats.disc) location tests, with exactly the masks and
placements each pipeline used: the fraction of disc pixels that stay visible in the masked view (armv3.mask_image: 224 mask resized
NEAREST to the image) and in the ring view (armv7.ring_zoom crop box).  Also: for HAM, the clean-row lesion features (E6, e6_v7.npy) were
made with the native-resolution manual segmentation, the disc rows' (a3feat hamloc) with the same segmentation resized to 224 (nearest);
the per-image disagreement between the two masks at native resolution is measured.
    python locdiag.py  -> results/final/loc_disc_survival.csv, loc_disc_survival_summary.csv, loc_mask_consistency.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "p27_padufes"), str(REP / "p26_panderm"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3")]
RES = ROOT / "results/final"; D224 = 27


def disc_mask(W, H, xy):
    im = Image.new("L", (W, H), 0); x, y = xy; sx, sy = W / 224, H / 224
    ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + D224) * sx - 1, (y + D224) * sy - 1], fill=255); return np.asarray(im) > 127


def up(m, W, H): return np.asarray(Image.fromarray((np.asarray(m) > 0).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127   # = armv3.mask_image


def ring_box(m, W, H):                                                                                                                 # = armv7.ring_zoom
    m = np.asarray(m) > 0; h, w = m.shape; ys, xs = np.nonzero(m)
    if len(ys) == 0: return 0, 0, H, W
    y0, y1, x0, x1 = ys.min() / h, (ys.max() + 1) / h, xs.min() / w, (xs.max() + 1) / w
    cy, cx = (y0 + y1) / 2 * H, (x0 + x1) / 2 * W; s = max(max(y1 - y0, x1 - x0) * 1.3, 0.25) * max(H, W)
    t, l = int(round(cy - s / 2)), int(round(cx - s / 2)); s = int(round(s)); return max(t, 0), max(l, 0), min(t + s, H), min(l + s, W)


def measure(ds, items):
    """items: (image, split, position, (W, H), mask224, xy)."""
    rows = []
    for n, sp, pos, (W, H), m, xy in items:
        dm = disc_mask(W, H, xy); nd = dm.sum(); ty, tx, by, bx = ring_box(m, W, H); box = np.zeros_like(dm); box[ty:by, tx:bx] = True
        rows.append({"dataset": ds, "image": n, "split": sp, "position": pos, "disc_px": int(nd), "masked_visible": float((dm & up(m, W, H)).sum() / nd),
                     "ring_visible": float((dm & box).sum() / nd), "mask_area224": float(np.asarray(m).mean())})
    return rows


def ham():
    H_ = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H_ / "table.csv"); M = dict(np.load(H_ / "masks224.npz")); pl = pd.read_pickle(H_ / "place.pkl")
    src = Path("/workspace/third_party/Derm1M/data/linear_probe/HAM-official-7-lp/images"); d = t[t.pres]; items = []
    for n, sp in zip(d.image, d.split):
        sz = Image.open(src / n).size
        for pos in ("outside", "inside"): items.append((n, sp, pos, sz, M[n], pl[n][pos]))
    return measure("HAM10000 (hamloc)", items)


def pad():
    import evaluate as P27, v8conf
    need, _ = v8conf.pad_loc_needed(); md = pd.read_csv(P27.W / "table.csv"); Mk = np.load(P27.W / "masks224.npy"); gi = {n: i for i, n in enumerate(md.img_id)}
    pl = pd.read_pickle(P27.W / "place.pkl"); items = []
    for n, sp in zip(need.img_id, need.split):
        sz = Image.open(P27.IM / (Path(n).stem + ".jpg")).size
        for pos in ("outside", "inside"): items.append((n, sp, pos, sz, Mk[gi[n]], pl[n][pos]))
    return measure("PAD-UFES-20 (E5)", items)


def bcn():
    import common as C, location as LOC, v8conf
    f, _ = v8conf.bcn_loc_needed(); M = dict(np.load(C.W / "masks224.npz")); fo = C.fold_ids(C.load_df()); items = []
    for n, gi_, ox, oy, ix, iy in zip(f.image, f.gi, f.ox, f.oy, f.ix, f.iy):
        sz = Image.open(LOC.IMG / n).size; sp = f"fold{fo[gi_]}"
        items += [(n, sp, "outside", sz, M[n], (ox, oy)), (n, sp, "inside", sz, M[n], (ix, iy))]
    return measure("BCN20000 (E2)", items)


def ham_mask_consistency():
    import e6
    H_ = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H_ / "table.csv"); M = dict(np.load(H_ / "masks224.npz")); rows = []
    nat = e6.masks(t)
    for n in t.image:
        a = nat[n].astype(bool); a = a if a.sum() else np.ones_like(a, bool); H, W = a.shape; b = up(M[n], W, H)
        rows.append({"image": n, "pres": bool(t.pres[t.image == n].iloc[0]), "native_px": int(a.sum()), "disagree_frac_of_image": float((a ^ b).mean()),
                     "iou": float((a & b).sum() / max((a | b).sum(), 1))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    R = pd.DataFrame(ham() + pad() + bcn()); R.to_csv(RES / "loc_disc_survival.csv.gz", index=False)
    S = []
    for (ds, pos), g in R.groupby(["dataset", "position"]):
        for sub, gg in (("all disc images", g), ("test only", g[g.split == "test"]) if not ds.startswith("BCN") else ("folds 0-4 (test folds)", g[g.split.isin([f"fold{k}" for k in range(5)])])):
            if not len(gg): continue
            S.append({"dataset": ds, "position": pos, "subset": sub, "n": len(gg), **{f"{v}_{k}": f(gg[v]) for v in ("masked_visible", "ring_visible")
                      for k, f in (("mean", np.mean), ("median", np.median), ("share_gt_10pct", lambda s: float((s > 0.10).mean())))}})
    S = pd.DataFrame(S); S.to_csv(RES / "loc_disc_survival_summary.csv", index=False); print(S.round(4).to_string(), flush=True)
    Hc = ham_mask_consistency(); Hc.to_csv(RES / "loc_mask_consistency_ham.csv.gz", index=False)
    print("HAM native vs 224-roundtrip mask: IoU mean", round(Hc.iou.mean(), 4), "median", round(Hc.iou.median(), 4), "min", round(Hc.iou.min(), 4),
          "| disagreeing pixels, mean share of image", round(Hc.disagree_frac_of_image.mean(), 5), flush=True)
