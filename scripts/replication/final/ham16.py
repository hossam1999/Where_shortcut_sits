"""A73 amendment 16: HAM10000 location test, no-disc rows through the disc rows' path.
    png    write /workspace/data/final/hamloc/clean_png/<stem>.png (lossless PNG of the same decoded image the disc renders were drawn on)
           for every no-disc row (a3feat set hamloc_clean: rows without a disc + all test rows, which are used without a disc in the clean test)
    check  on a sample of disc images (both positions): assert the clean PNG equals the decoded source, the masks are the same arrays, and the
           masked / ring view inputs (v8feats.VIEWS, exactly as fed to the encoder) of the no-disc and disc versions differ ONLY inside the
           disc's pixels -> results/final/ham_am16_check.json; exits 3 on failure
    cbd    the same disc / no-disc consistency check for the CBDebug location rows (a3.loc_cbdebug: cbd224 vs cbdloc_*) before scoring
           -> results/final/cbd_am16_check.json; exits 3 on failure"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(REP / "v8"), str(REP / "v7l_p1"), str(REP / "arm_v3"), str(REP / "p16_cbdebug")]
H = Path("/workspace/data/final/hamloc"); SRC = Path("/workspace/third_party/Derm1M/data/linear_probe/HAM-official-7-lp/images"); RES = ROOT / "results/final"; D224 = 27


def _png(n):
    out = H / "clean_png" / f"{Path(n).stem}.png"
    if not out.exists(): Image.open(SRC / n).convert("RGB").save(out)
    return n


def png():
    import a3feat
    from concurrent.futures import ProcessPoolExecutor
    (H / "clean_png").mkdir(exist_ok=True); keys, _ = a3feat.loaders("hamloc_clean")
    with ProcessPoolExecutor(4) as ex: list(ex.map(_png, keys, chunksize=64))
    print("HAM16_PNG_DONE", len(keys), flush=True)


def _view_diff_ok(a0, a1, m, ind, views):
    """True if every pixel that differs between the view inputs of a0 and a1 is a disc pixel (ind: H x W bool, disc indicator)."""
    import v8feats as VF
    res = {}
    ii = np.repeat(ind[..., None].astype(np.uint8) * 255, 3, 2)
    for v in views:
        x0, x1 = np.asarray(VF.VIEWS[v](a0, m)), np.asarray(VF.VIEWS[v](a1, m))
        if v == "masked": d_ind = ind
        else:                                                              # same crop box (depends on the mask only) applied to the indicator
            import armv7; d_ind = np.asarray(armv7.ring_zoom(ii, m))[..., 0] == 255
            assert x0.shape == x1.shape == d_ind.shape + (3,)
        diff = (x0 != x1).any(2); res[v] = {"diff_px": int(diff.sum()), "diff_outside_disc_px": int((diff & ~d_ind).sum())}
    return res


def check(n_sample=300):
    import a3feat
    t = pd.read_csv(H / "table.csv"); pl = pd.read_pickle(H / "place.pkl"); kc, lc = a3feat.loaders("hamloc_clean"); kcs = set(kc)
    Mc = a3feat.masks_for("hamloc_clean", kc); rng = np.random.default_rng(20261217)
    d = t[t.pres & (t.split == "test")]; samp = list(rng.choice(d.image.to_numpy(), min(n_sample, len(d)), replace=False))
    tr = t[t.pres & (t.split != "test")]; samp += list(rng.choice(tr.image.to_numpy(), 50, replace=False))   # disc-train images: not in hamloc_clean
    rep = {"n_sample": len(samp), "fail": [], "max_diff_outside_disc_px": 0}
    for pos in ("outside", "inside"):
        kd, ld = a3feat.loaders(f"hamloc_{pos}"); Md = a3feat.masks_for(f"hamloc_{pos}", kd)
        for n in samp:
            src = np.asarray(Image.open(SRC / n).convert("RGB"))
            a0 = np.asarray(Image.open(H / "clean_png" / f"{Path(n).stem}.png").convert("RGB")) if n in kcs else src
            if n in kcs: assert np.array_equal(lc(n), src) and np.array_equal(a0, src), ("clean png != decoded source", n)
            m = Mc[n] if n in kcs else dict(np.load(H / "masks224.npz"))[n]; assert np.array_equal(m, Md[n]), ("mask differs", n)
            a1 = ld(n); assert a1.shape == a0.shape and a1.dtype == a0.dtype == np.uint8
            W_, H_ = a0.shape[1], a0.shape[0]; im = Image.new("L", (W_, H_), 0); x, y = pl[n][pos]; sx, sy = W_ / 224, H_ / 224
            ImageDraw.Draw(im).ellipse([x * sx, y * sy, (x + D224) * sx - 1, (y + D224) * sy - 1], fill=255); ind = np.asarray(im) > 127
            raw = (a0 != a1).any(2); r = _view_diff_ok(a0, a1, m, ind, ("masked", "ring"))
            bad = int((raw & ~ind).sum()) + sum(v["diff_outside_disc_px"] for v in r.values())
            rep["max_diff_outside_disc_px"] = max(rep["max_diff_outside_disc_px"], bad)
            if bad: rep["fail"].append({"image": n, "position": pos, "raw_outside": int((raw & ~ind).sum()), **{k: v for k, v in r.items()}})
    rep["pass"] = not rep["fail"]; json.dump(rep, open(RES / "ham_am16_check.json", "w"), indent=1)
    print("HAM16_CHECK", "PASS" if rep["pass"] else "FAIL", rep["n_sample"], "images x 2 positions; failures", len(rep["fail"]), flush=True)
    if not rep["pass"]: sys.exit(3)


def cbd():
    """CBDebug location (a3.loc_cbdebug): no-disc rows = a3feat 'cbd224' (P16 images224.npz), disc rows = 'cbdloc_<pos>' (P16 disc_images.npz)."""
    import a3feat
    from wtss.synthetic import find_best_placements_for_mask
    z = np.load("/workspace/data/p16_cbdebug/images224.npz"); X = z["X"]; ids = [str(i) for i in z["ids"]]; pos = {k: i for i, k in enumerate(ids)}
    M = np.load("/workspace/data/p16_cbdebug/masks224.npy"); kc, lc = a3feat.loaders("cbd224"); Mc = a3feat.masks_for("cbd224", kc)
    rep = {"images224_shape": list(X.shape), "masks224_shape": list(M.shape), "fail": []}
    # pooled feature files: same tag family / code path for both kinds of rows
    rep["feature_files"] = {t: [str(p.name) for p in sorted(Path("/workspace/data/v8/feats").glob(f"a3_{t}_pd_*.npy"))] for t in ("cbd224", "cbdloc_outside", "cbdloc_inside")}
    rng = np.random.default_rng(20261217)
    for v, key in (("outside", "0.00"), ("inside", "1.00")):
        kd, ld = a3feat.loaders(f"cbdloc_{v}"); Md = a3feat.masks_for(f"cbdloc_{v}", kd); samp = list(rng.choice(np.array(kd), min(300, len(kd)), replace=False))
        for n in samp:
            n = str(n); a0, a1 = lc(n), ld(n); m0, m1 = Mc[n], Md[n]
            ok = {"same_mask": bool(np.array_equal(m0, m1)), "same_shape_dtype": a0.shape == a1.shape == (224, 224, 3) and a0.dtype == a1.dtype == np.uint8,
                  "mask_is_P16": bool(np.array_equal(m0, M[pos[n]]))}
            p = find_best_placements_for_mask(M[pos[n]], n, [0.0, 1.0], D224, D224)[key]; im = Image.new("L", (224, 224), 0)
            ImageDraw.Draw(im).ellipse([p["x"], p["y"], p["x"] + D224 - 1, p["y"] + D224 - 1], fill=255); ind = np.asarray(im) > 127
            raw = int(((a0 != a1).any(2) & ~ind).sum()); r = _view_diff_ok(a0, a1, m0, ind, ("masked", "ring"))
            bad = raw + sum(x["diff_outside_disc_px"] for x in r.values())
            if bad or not all(ok.values()): rep["fail"].append({"image": n, "position": v, **ok, "raw_outside": raw, **r})
        rep[f"n_{v}"] = len(samp)
    rep["pass"] = not rep["fail"]; json.dump(rep, open(RES / "cbd_am16_check.json", "w"), indent=1, default=str)
    print("CBD16_CHECK", "PASS" if rep["pass"] else "FAIL", "failures", len(rep["fail"]), rep["feature_files"], flush=True)
    if not rep["pass"]: sys.exit(3)


if __name__ == "__main__":
    {"png": png, "check": check, "cbd": cbd}[sys.argv[1]]()
