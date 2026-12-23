"""A79 steps 0 and 2: images, masks, folds, designs, placements, features.  Labels are used only for strata, folds and counts.
    python hl_prep.py table      hair groups (asserted counts); missing images read one by one from the official archive; sha256 of every file
    python hl_prep.py masks      GPU: P27.masks (unchanged) for images without a mask from A77
    python hl_prep.py design     lesion groups, folds, both designs, support, balance
    python hl_prep.py place      CPU: A74's placement and render audit for training / validation images A77 did not cover; audit of every masked image
    python hl_prep.py feats      GPU: pdfeat (W blocks) of what is missing; every input is checked against its audited hash
    python hl_prep.py check      hashes"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
if STAGE in ("table", "design", "place"): os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["OMP_NUM_THREADS"] = "1"
import io, json, struct, time, types, urllib.request, zipfile, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import hl as H, n19_prep as Q; N, lc = H.N, H.lc
assert Path(Q.__file__).resolve() == H.EXT / "natural19/n19_prep.py"
URL = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip"; ZIP_BYTES = 9771618190; IMG = H.PRIV / "images"; WORKERS = 10


def save(n, o): (H.PRIV / n).write_text(json.dumps(o, indent=1, default=str)); print(n, json.dumps(o, default=str)[:3500], flush=True)


def path(i): p = Q.IMG / f"{i}.jpg"; return p if p.exists() else IMG / f"{i}.jpg"


def read(i): return lc.clean_image(path(i))


def table_(): return pd.read_csv(H.PRIV / "table.csv", dtype={"image": str, "raw": str, "lesion": str, "group": str})


def _range(a, b):
    for t in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=60) as r: x = r.read(); assert r.status == 206 and len(x) == b - a; return x
        except Exception as e: err = e; time.sleep(2 * (t + 1))
    raise err


class Remote(io.RawIOBase):
    """Seekable view of the archive, for its directory only."""
    def __init__(self): self.p = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o + (0 if w == 0 else self.p if w == 1 else ZIP_BYTES); return self.p
    def readinto(self, b): n = min(len(b), ZIP_BYTES - self.p); b[:n] = _range(self.p, self.p + n) if n else b""; self.p += n; return n


def _fetch(z):
    """One member: local header, stored or deflated data, size and CRC checked."""
    i = Path(z.filename).stem.replace("_downsampled", ""); f = IMG / f"{i}.jpg"
    if f.exists() and f.stat().st_size == z.file_size: return 0
    b = _range(z.header_offset, min(ZIP_BYTES, z.header_offset + 30 + 1024 + z.compress_size)); assert b[:4] == b"PK\x03\x04"; a, e = struct.unpack("<HH", b[26:30]); s = 30 + a + e; x = b[s:s + z.compress_size]
    if len(x) < z.compress_size: x = _range(z.header_offset + s, z.header_offset + s + z.compress_size)
    x = zlib.decompress(x, -15) if z.compress_type == 8 else x; assert len(x) == z.file_size and zlib.crc32(x) == z.CRC, i; t = f.with_suffix(".tmp"); t.write_bytes(x); t.rename(f); return len(b)


def table():
    gt = pd.read_csv(N.PRIV / "dl/ISIC_2019_Training_GroundTruth.csv"); md = pd.read_csv(N.PRIV / "dl/ISIC_2019_Training_Metadata.csv", dtype=str); d = H.cohort(gt, md, pd.read_csv(H.OVERLAP, dtype={"image": str})); c = {(g, int(y)): int(n) for (g, y), n in d.groupby(["hair", "y"]).size().items()}; assert c == H.EXPECT, c
    IMG.mkdir(parents=True, exist_ok=True); miss = set(d.image[[not (Q.IMG / f"{i}.jpg").exists() for i in d.image]]); got = 0
    with zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 20)) as z: inf = {Path(q.filename).stem.replace("_downsampled", ""): q for q in z.infolist() if q.filename.lower().endswith(".jpg")}
    assert len(inf) == 25331 and miss <= set(inf)
    with ThreadPoolExecutor(24) as ex: got = sum(ex.map(_fetch, [inf[i] for i in sorted(miss)]))
    assert all(path(i).stat().st_size == inf[i].file_size for i in d.image)
    with ProcessPoolExecutor(WORKERS) as ex: d["sha256"] = list(ex.map(lc.sha_file, [str(path(i)) for i in d.image], chunksize=64))
    d.to_csv(H.PRIV / "table.csv", index=False); save("prep_table.json", {"counts": {f"{g} {'melanoma' if y else 'other'}": n for (g, y), n in c.items()}, "images": len(d), "images_from_A77": len(d) - len(miss), "images_fetched": len(miss), "bytes_fetched": got, "byte_identical_extra_files": int(len(d) - d.sha256.nunique()), "source": d.source.value_counts().to_dict(), "files_sha256": lc.sha_text(f"{i} {s}" for i, s in zip(d.image, d.sha256))})


def masks():
    import torch; from PIL import Image; assert torch.cuda.is_available() and lc.sha_file(Q.UNET) == Q.UNET_SHA; sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as P27; lc.check_modules("evaluate")
    d = table_(); _, tv = Q.used(); A = np.load(N.PRIV / "masks224.npy", mmap_mode="r"); ix = {i: j for j, i in enumerate(tv)}; assert len(A) == len(tv); need = [i for i in d.image if i not in ix]; pos = {i: j for j, i in enumerate(need)}; fut = {}; ex = ThreadPoolExecutor(WORKERS)
    def opened(p):                                                                  # as A77: P27.masks unchanged, on our clean arrays decoded ahead
        j = pos[Path(p).stem]
        for q in range(j, min(j + 96, len(need))):
            if q not in fut: fut[q] = ex.submit(read, need[q])
        a = fut[j].result(); fut[j] = None; return Image.fromarray(a)
    P27.Image = types.SimpleNamespace(open=opened, BILINEAR=Image.BILINEAR); M = P27.masks(pd.DataFrame({"img_id": need})); out = np.stack([np.asarray(A[ix[i]]) if i in ix else M[pos[i]] for i in d.image]).astype(M.dtype); np.save(H.PRIV / "masks224.npy", out); f = out.reshape(len(out), -1) > 0; e = f.all(1) | ~f.any(1)
    save("prep_masks.json", {"images": len(d), "from_A77": len(d) - len(need), "computed": len(need), "empty_mask": int(e.sum()), "empty_by_group": pd.Series(d.hair[e]).value_counts().to_dict(), "sha256": lc.sha_file(H.PRIV / "masks224.npy")}); print("MASKS_DONE")


def design():
    d = table_(); M = np.load(H.PRIV / "masks224.npy"); f = M.reshape(len(M), -1) > 0; d["area"] = f.mean(1); d["row"] = np.arange(len(d)); d["empty"] = f.all(1) | ~f.any(1); n0 = len(d); k = d[~d["empty"]].reset_index(drop=True); before = pd.Series([i if pd.isna(q) else q for i, q in zip(k.image, k.lesion)]).nunique()
    k["group"] = H.lesion_groups(k); k["fold"] = H.folds(k.y.to_numpy(), k.group.to_numpy()); assert (k.groupby("group").fold.nunique() == 1).all(); cuts, rep = H.AREA_CUTS, {}
    E = H.main_design(k, cuts=cuts); s = H.support(E); rep["support"] = s.to_dict("records")
    if not s.ok.all(): cuts = H.AREA_CUTS[1:]; E = H.main_design(k, cuts=cuts); s = H.support(E); rep["support_after_merging_two_smallest_bins"] = s.to_dict("records")
    D = {"main": E, "source": H.source_design(k), "nocorner": H.main_design(k[~k.corner], tag="nocorner", cuts=cuts)}
    for q, e in D.items(): H.check_design(e, k)
    if not s.ok.all(): save("prep_design.json", {**rep, "result": "insufficient support"}); raise SystemExit("INSUFFICIENT SUPPORT")
    rows = pd.concat([e.assign(design=q, fold=f_, set=s_) for q, x in D.items() for (f_, s_), e in x.items()]); rows.to_csv(H.PRIV / "design.csv", index=False); k.to_csv(H.PRIV / "cohort.csv", index=False)
    cnt = rows.groupby(["design", "fold", "set"]).apply(lambda e: pd.Series({"images": len(e), "melanoma": int((e.y == 1).sum()), "other": int((e.y == 0).sum()), "melanoma_with_hair": int(((e.y == 1) & (e.a == 1)).sum()), "other_with_hair": int(((e.y == 0) & (e.a == 1)).sum())}), include_groups=False).reset_index(); H.RES.mkdir(parents=True, exist_ok=True); cnt.insert(0, "label", "*"); cnt.to_csv(H.RES / "counts.csv", index=False)
    b = pd.concat([H.balance(x, k if q != "nocorner" else k[~k.corner]).assign(design=q) for q, x in D.items()]); b.insert(0, "label_", "*"); b.rename(columns={"label": "class"}).rename(columns={"label_": "label"}).to_csv(H.RES / "balance.csv", index=False)
    save("prep_design.json", {**rep, "area_cuts": cuts, "images": n0, "removed_empty_mask": int(n0 - len(k)), "used_images": len(k), "lesion_ids_or_single_images": int(before), "groups_after_merging_identical_files": int(k.group.nunique()), "without_lesion_id": int(k.lesion.isna().sum()), "median_area": {f"{g}": round(float(v), 4) for g, v in k.groupby("hair").area.median().items()}, "corner_images": int(k.corner.sum()), "unique_images_in_designs": int(rows.image.nunique()),
        "fold_table": k.groupby("fold").agg(images=("y", "size"), melanoma=("y", "sum")).reset_index().to_dict("records"), "sha256": {"design": lc.sha_file(H.PRIV / "design.csv"), "cohort": lc.sha_file(H.PRIV / "cohort.csv")}}); print("DESIGN_DONE"); print(cnt.groupby(["design", "set"]).mean(numeric_only=True).drop(columns="fold").round(0).to_string()); print(b.round(3).to_string())


def _job(a):
    i, mask, need = a; r, ok = lc.place(mask, i); x = read(i); y = _MI(x, mask); from PIL import Image; from wtss.utils import MEAN_RGB
    g = np.asarray(Image.fromarray((mask > 0).astype(np.uint8) * 255).resize((x.shape[1], x.shape[0]), Image.NEAREST)) > 127; o = {"image": i, "feasible": ok, **r, "bad": int((y[g] != x[g]).any()) + int((y[~g] != np.asarray(MEAN_RGB, np.uint8)).any()) + int(y.shape != x.shape), "sha_clean": lc.sha_array(x), "sha_masked": lc.sha_array(y), "disc_needed": need}
    if ok and need:
        q = types.SimpleNamespace(**r)
        for v in lc.POS: xy = lc.xy_of(q, v); b = _P27.render(x, xy); fp = _M.St.disc_footprint(x.shape, xy); o["bad"] += int(((b != x).any(2) & ~fp).sum()) + int(b.shape != x.shape) + int((b[fp] != 0).any()); o["sha_" + v] = lc.sha_array(b)
    return o


def place():
    global _M, _P27, _MI
    _M = lc.cpu_mods(); sys.path[:0] = [str(lc.REP / "p27_padufes"), str(lc.REP / "arm_v3")]; import evaluate as _P27, armv3; lc.check_modules("evaluate", "armv3"); _MI = armv3.mask_image; import multiprocessing as mp
    e = pd.read_csv(H.PRIV / "design.csv", dtype={"image": str}); k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); row = dict(zip(k.image, k.row)); M = np.load(H.PRIV / "masks224.npy"); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}).set_index("image"); names = sorted(set(e.image)); tv = set(e.image[e.set.str.match("train|val")]); have = set(T.index)
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("fork")) as ex: d = pd.DataFrame(list(ex.map(_job, [(i, M[row[i]], i in tv and i not in have) for i in names], chunksize=16)))
    assert int(d.bad.sum()) == 0, f"audit failed: {int(d.bad.sum())}"; o = d[d.image.isin(have)]; t = T.loc[o.image]; assert (t.feasible.to_numpy() == o.feasible.to_numpy()).all() and (t.sha_clean.to_numpy() == o.sha_clean.to_numpy()).all(), "A77's placement or clean array is not reproduced"
    d["trainval"] = d.image.isin(tv); d.to_csv(H.PRIV / "place.csv", index=False); f = set(d.image[d.feasible]); L = []
    for (q, k_, s), g in e[e.set.str.match("train|val")].groupby(["design", "fold", "set"]): x = ~g.image.isin(f); L.append({"design": q, "fold": int(k_), "set": s, "without_disc_place": int(x.sum()), "melanoma": int((x & (g.y == 1)).sum()), "of": len(g)})
    pd.DataFrame(L).assign(label="*").to_csv(H.RES / "t4_left_out.csv", index=False); n = d.disc_needed & d.feasible
    save("prep_place.json", {"images": len(d), "training_or_validation": len(tv), "covered_by_A77": int(d.trainval[d.image.isin(have)].sum()), "not_feasible_training_or_validation": int((d.trainval & ~d.feasible).sum()), "new_disc_images_per_position": int(n.sum()), "audit": {"masked_images": len(d), "renders": 2 * int(n.sum()), "wrong_pixels": 0}, "A77_overlap_reproduced": len(o), "place_sha256": lc.sha_file(H.PRIV / "place.csv")}); print("PLACE_DONE")


def feats():
    P = Q._gpu(); import evaluate as P27, armv3; lc.check_modules("evaluate", "armv3"); P.OUT = H.PRIV / "pd"; P.OUT.mkdir(exist_ok=True); d = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); R = {q.image: q for q in d.itertuples()}; k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); row = dict(zip(k.image, k.row)); M = np.load(H.PRIV / "masks224.npy"); have = set(np.load(H.A77PD / "n19_clean.npz")["keys"].astype(str)); n = d.disc_needed & d.feasible
    make = {"clean": lambda i: read(i), "masked": lambda i: armv3.mask_image(read(i), M[row[i]]), **{v: (lambda i, v=v: P27.render(read(i), lc.xy_of(R[i], v))) for v in lc.POS}}; names = {"clean": [i for i in d.image if i not in have], "masked": list(d.image), **{v: list(d.image[n]) for v in lc.POS}}
    def loader(v):
        def load(i):
            a = make[v](i)
            if lc.sha_array(a) != getattr(R[i], "sha_" + v): raise RuntimeError(f"{i} {v}: input differs from the audited array")
            return a
        return load
    P.loaders = lambda q: (names[q.split("_", 1)[1]], loader(q.split("_", 1)[1]))
    for v in ("clean", "masked") + lc.POS: P.run(f"hl_{v}")
    print("FEATS_DONE", flush=True)


def check():
    d = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); st = H.Store.load(("clean", "masked") + lc.POS, set(d.image)); assert set(st.pos["clean"]) == set(d.image) == set(st.pos["masked"]); f = set(d.image[d.trainval & d.feasible]); assert all(f <= set(st.pos[v]) for v in lc.POS)
    c, q = (st.F[v][1][[st.pos[v][i] for i in d.image]].astype(np.float32) for v in ("clean", "masked")); same = np.abs(c - q).max((1, 2)) == 0          # equal features are right only where the encoder's own input (its centre crop) is equal
    Q._gpu(); import armv3; from PIL import Image; lc.check_modules("armv3"); tf = armv3._encoder()[1]; k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); row = dict(zip(k.image, k.row)); M = np.load(H.PRIV / "masks224.npy")
    def equal(i): a = read(i); return bool((tf(Image.fromarray(a)) == tf(Image.fromarray(armv3.mask_image(a, M[row[i]])))).all())
    other = np.random.default_rng(0).choice(d.image[~same], 300, replace=False); assert all(equal(i) for i in d.image[same]) and not any(equal(i) for i in other), "masked features do not follow from the masked images"
    save("prep_feats.json", {"images": len(d), "masked_equals_whole_after_the_encoder_crop": int(same.sum()), "files": {str(p): {"images": int(len(np.load(p)["keys"])), "sha256": lc.sha_file(p)} for v in H.FEATS for p in H.FEATS[v]}, "design_sha256": lc.sha_file(H.PRIV / "design.csv"), "cohort_sha256": lc.sha_file(H.PRIV / "cohort.csv"), "place_sha256": lc.sha_file(H.PRIV / "place.csv"), "masks_sha256": lc.sha_file(H.PRIV / "masks224.npy")}); print("CHECK_DONE")


if __name__ == "__main__": {"table": table, "masks": masks, "design": design, "place": place, "feats": feats, "check": check}[STAGE]()
