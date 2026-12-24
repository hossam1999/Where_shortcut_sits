"""A84 step 3: what is missing on this machine is rebuilt with the committed code.  Label-free but for the disc assignment (as in every earlier study).
    python cm_feats.py n19x                          ISIC 2019 images of the bias-0.9 sets that had no mask yet: folder for A77's own n19_prep.py (masks | place | discs, run with N19_PRIV)
    python cm_feats.py table HAM10000 | PAD          CPU / GPU: masks, placements, disc assignment (hamloc.py's and evaluate.py's functions and rules), render audit, checks against the recorded counts
    python cm_feats.py w HAM10000 | PAD              GPU: PanDerm-L W blocks (pdfeat.run), unmodified / inside / outside
    python cm_feats.py crop ISIC2018 | ISIC2019 | HIBA | HAM10000 | PAD | hair       GPU: the lesion crop of T4-9-Z (armv7.ring_zoom; armv3 class token and mean patch token, 8 dihedral views)
    python cm_feats.py hashes                        CPU: features.json
Renders are made in memory; no image is written."""
import os, sys
STAGE = sys.argv[1] if __name__ == "__main__" else ""
if STAGE in ("n19x", "hashes") or sys.argv[1:3] == ["table", "HAM10000"]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
CUDA = os.environ.get("CUDA_VISIBLE_DEVICES")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cm; lc, N, H, el, ROOT = cm.lc, cm.N, cm.H, cm.el, cm.ROOT; REP = lc.REP; D = Path("/workspace/data")
if CUDA is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
W = cm.PRIV; N19X = W / "n19x"; HAMI = D / "p1_dermfmzero/lp/linear_probe/HAM-official-7-lp"; P27W = D / "p27_padufes"
RECORDED = {"HAM10000": ("a8_p3", "ham"), "PAD": ("a8", "pad")}


def by_path(*names):
    for p in ("arm_v3", "p27_padufes", "final", "v17", "v8", "v7l_p1", "p26_panderm"): sys.path.append(str(REP / p))
    sys.path.insert(0, str(ROOT / "src")); return [__import__(n) for n in names]


def put(p, **k): p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name("tmp_" + p.name); np.savez(t, **k); os.replace(t, p)


# ------------------------------------------------------------------ ISIC 2019: images of bias 0.9 that no earlier study masked
def n19x():
    """used.csv of the new images for n19_prep.py, whose stages masks, place and discs then run unchanged in this folder."""
    N19X.mkdir(parents=True, exist_ok=True); u = pd.read_csv(N.PRIV / "used.csv", dtype={"image": str}); new = u[~u.trainval].assign(trainval=True); new.to_csv(N19X / "used.csv", index=False)
    for q in ("images", "traps", "dl"):
        if not (N19X / q).exists(): (N19X / q).symlink_to(N.PRIV / q)
    print("N19X", len(new), "images")


# ------------------------------------------------------------------ HAM10000 and PAD-UFES-20: table, masks, places
def image_of(ds):
    """The registered source array of an image: HAM10000 the released file, PAD-UFES-20 the 512-pixel copy of fetch.py."""
    if ds == "HAM10000": return lambda n: np.asarray(Image.open(HAMI / "images" / n).convert("RGB"))
    P27, = by_path("evaluate"); return P27.load


def _place(a): import hamloc; return hamloc._place(a)


def _audit(a):
    ds, n, xy = a; import stages, evaluate as P27; x = image_of(ds)(n); o = {"image": n, "bad": 0, "sha_clean": lc.sha_array(x)}
    for v in lc.POS: b = P27.render(x, xy[v]); fp = stages.disc_footprint(x.shape, xy[v]); o["bad"] += int(((b != x).any(2) & ~fp).sum()) + int((b[fp] != 0).any()); o["sha_" + v] = lc.sha_array(b)
    return o


def table(ds):
    import multiprocessing as mp; from concurrent.futures import ProcessPoolExecutor
    by_path("hamloc", "evaluate"); import hamloc, evaluate as P27; from wtss.synthetic import presence_vector
    if ds == "HAM10000":
        import e6; e6.SEG = D / "ham_seg/HAM10000_segmentations_lesion_tschandl"; d = pd.read_csv(HAMI / "meta.csv"); d["image"] = d.image_path.str.split("/").str[-1]; d["mal"] = d.diag.isin(hamloc.MAL).astype(int)
        M = e6.masks(d); M = {n: np.asarray(Image.fromarray(q * 255).resize((224, 224), Image.NEAREST)) // 255 for n, q in M.items()}; M = {n: (q.astype(np.uint8) if q.sum() else np.ones_like(q, np.uint8)) for n, q in M.items()}          # hamloc.prep, the same lines
        les = N.lesions(); d["group"] = [les[Path(n).stem] for n in d.image]; envs = (("train", "train_corr"), ("val", "train_corr"), ("test", "test_rev"))
    else:
        d = P27.table().rename(columns={"img_id": "image", "patient_id": "group"}); q = P27.masks(d.rename(columns={"image": "img_id"})); M = dict(zip(d.image, q)); envs = (("train", "train_corr"), ("val", "train_corr"), ("test", "test_rev"))     # locprep.table: validation in the training environment
    with ProcessPoolExecutor(10, mp_context=mp.get_context("fork")) as ex: P = list(ex.map(_place, [(n, M[n]) for n in d.image], chunksize=64))
    d["out_achieved"], d["in_achieved"] = [p[3] for p in P], [p[4] for p in P]; d["ox"], d["oy"], d["ix"], d["iy"] = zip(*[(*p[1], *p[2]) for p in P]); d["feasible"] = (d.out_achieved <= .02) & (d.in_achieved >= .95); d = d[d.feasible].reset_index(drop=True); d["pres"] = False
    for s, env in envs: i = (d.split == s).to_numpy(); d.loc[i, "pres"] = presence_vector(d.image[i].tolist(), d.mal[i].tolist(), 0, env)
    lc.cpu_mods() if ds == "HAM10000" else sys.path.insert(0, str(lc.EXT))
    with ProcessPoolExecutor(10, mp_context=mp.get_context("fork")) as ex: A = pd.DataFrame(list(ex.map(_audit, [(ds, r.image, {"outside": (r.ox, r.oy), "inside": (r.ix, r.iy)}) for r in d.itertuples()], chunksize=32)))
    assert (A.image == d.image).all() and int(A.bad.sum()) == 0, "render audit failed"; d = d.join(A.drop(columns="image")); f, k = RECORDED[ds]; c = next(q for q in json.load(open(ROOT / f"results/extensions/a7_a8_pad/choices_{f}.json"))["choices"] if q["dataset"] == k and q.get("arm") == "T4"); t = d[d.split == "train"]
    got = {"n_originals": len(t), "train_class": np.bincount(t.mal, minlength=2).tolist(), "train_pres": int(t.pres.sum())}; o = W / ds; o.mkdir(parents=True, exist_ok=True); keep = ["image", "mal", "group", "split", "pres", "ox", "oy", "ix", "iy", "sha_clean", "sha_inside", "sha_outside"]
    d[keep].to_csv(o / "table.csv", index=False); np.savez_compressed(o / "masks224.npz", **{n: M[n] for n in d.image}); r = {"set": ds, "images": len(M), "feasible": len(d), "splits": {s: {"images": len(g), "malignant": int(g.mal.sum()), "marked": int(g.pres.sum())} for s, g in d.groupby("split")}, "training_set_now": got, "training_set_recorded": {q: c[q] for q in got}, "render_audit": {"renders": 2 * len(d), "changed_pixels_outside_the_disc": 0}, "table_sha256": lc.sha_file(o / "table.csv")}
    (o / "table.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1), flush=True)


def table_of(ds): return pd.read_csv(W / ds / "table.csv", dtype={"image": str, "group": str})


def loader_of(ds, v):
    """(names, load) of one version; every input is compared with its audited hash.  Discs: all training images, elsewhere only the marked ones."""
    import evaluate as P27; d = table_of(ds); q = d if v == "clean" else d[(d.split == "train") | d.pres]; R = {r.image: r for r in q.itertuples()}; src = image_of(ds)
    def load(n):
        r = R[n]; a = src(n); a = a if v == "clean" else P27.render(a, lc.xy_of(r, v))
        if lc.sha_array(a) != getattr(r, "sha_" + v): raise RuntimeError(f"{n} {v}: input differs from the audited array")
        return a
    return list(q.image), load


def w(ds):
    P, _ = by_path("pdfeat", "evaluate"); import torch; assert torch.cuda.is_available() and Path(P.__file__).resolve() == REP / "final/pdfeat.py"; P.OUT = W / "pd"; P.OUT.mkdir(parents=True, exist_ok=True); P.loaders = lambda s: loader_of(ds, s.rsplit("_", 1)[1])
    for v in cm.VIEWS: P.run(f"{ds}_{v}")


# ------------------------------------------------------------------ lesion crops
def crop_inputs(ds):
    """{version: (names, load)} and masks {name: 224 x 224}: the same arrays and masks as the W blocks and the disc places of that set."""
    if ds in RECORDED: by_path("evaluate"); return {v: loader_of(ds, v) for v in cm.VIEWS}, dict(np.load(W / ds / "masks224.npz"))
    if ds == "ISIC2018": F, = by_path("a3feat"); q = {v: F.loaders("cbd224" if v == "clean" else f"cbdloc_{v}") for v in cm.VIEWS}; q = {v: ([str(k) for k in K], f) for v, (K, f) in q.items()}; return q, F.masks_for("cbd224", q["clean"][0])
    if ds == "HIBA": by_path("armv3"); import evaluate as P27, armv3, el_prep; names, M, disc, _, _ = el_prep.make_inputs(P27, armv3); return {v: (names, disc(v)) for v in cm.VIEWS}, M
    by_path("evaluate"); import evaluate as P27
    if ds == "ISIC2019":
        sys.path.insert(0, str(cm.EXT / "natural19")); import n19_prep as Q; T, M = [], {}
        for f in (N.PRIV, N19X): t = pd.read_csv(f / "table.csv", dtype={"image": str}); G = np.load(f / "masks224.npy", mmap_mode="r"); assert len(G) == len(t); M.update({i: G[j] for j, i in enumerate(t.image)}); T.append(t)
        read = Q.read
    else:                                                                           # hair: only the images of A79's main design
        sys.path.insert(0, str(cm.EXT / "hair_location")); import hl_prep as Q; t = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str}); r = dict(zip(k.image, k.row)); G = np.load(H.PRIV / "masks224.npy", mmap_mode="r"); u = set(el.main_design().image); t = t[t.image.isin(u)].reset_index(drop=True); M = {i: G[r[i]] for i in t.image}; read = Q.read
        a77 = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}).set_index("image"); t["feasible"] = t.feasible & t.trainval          # discs exist only for training / validation images
        for v in ("inside", "outside"):                                             # A79's table leaves the disc hashes of images rendered by A77 empty: they stand in A77's table
            q = t.feasible & t["sha_" + v].isna(); assert not t.disc_needed[q].any(); t.loc[q, "sha_" + v] = a77["sha_" + v].loc[t.image[q]].to_numpy(); assert t.loc[t.feasible, "sha_" + v].notna().all()
        T = [t]
    T = pd.concat(T, ignore_index=True); R = {r.image: r for r in T.itertuples()}
    def make(v):
        def load(i):
            a = read(i); a = a if v == "clean" else P27.render(a, lc.xy_of(R[i], v))
            if lc.sha_array(a) != getattr(R[i], "sha_" + v): raise RuntimeError(f"{i} {v}: input differs from the audited array")
            return a
        return load
    return {v: (list(T.image if v == "clean" else T.image[T.feasible]), make(v)) for v in cm.VIEWS}, M


def crop(ds):
    I, M = crop_inputs(ds); import torch, armv3; sys.path.append(str(REP / "arm_v3")); import armv7; assert torch.cuda.is_available(); m, tf = armv3._encoder()
    class Z(torch.utils.data.Dataset):
        def __init__(s, v): s.k, s.load = I[v]
        def __len__(s): return len(s.k)
        def __getitem__(s, i): return tf(armv7.ring_zoom(s.load(s.k[i]), np.asarray(M[s.k[i]])))
    for v in cm.VIEWS:
        o = W / f"crop/{ds}_{v}.npz"
        if o.exists(): print("exists", o.name, flush=True); continue
        z = Z(v); out = []; t0 = time.time()
        with torch.inference_mode():                                                 # the lines of A80's fo_bcn_prep.py
            for b, x in enumerate(torch.utils.data.DataLoader(z, batch_size=64, num_workers=5, pin_memory=True)):
                x = x.cuda(non_blocking=True); out.append((sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8).float().cpu().numpy())
                if b % 40 == 0: print(ds, v, b * 64, "/", len(z), f"{time.time() - t0:.0f}s", flush=True)
        F = np.concatenate(out).astype(np.float16); assert F.shape == (len(z), 2048) and np.isfinite(F).all(); put(o, keys=np.array(z.k, dtype=str), F=F); print("CROP_DONE", ds, v, F.shape, f"{(time.time() - t0) / len(z):.3f} s/img", flush=True)


def hashes():
    cm.RES.mkdir(parents=True, exist_ok=True); f = sorted([*W.glob("pd/*.npz"), *W.glob("crop/*.npz"), *N19X.glob("pd/*.npz"), *W.glob("*/table.csv")]); o = {"utc": time.strftime("%F %H:%M", time.gmtime()), "recipe": {"pd": "pdfeat.run, PanDerm-L, 8 views, blocks 15, 18, 21 and the pooled feature", "crop": "armv7.ring_zoom, armv3 class token and mean patch token of the last four layers, 8 views"}, "tables": {ds: json.load(open(W / ds / "table.json")) for ds in RECORDED if (W / ds / "table.json").exists()}, "features": {}}
    for p in f:
        q = {"sha256": lc.sha_file(p)}
        if p.suffix == ".npz": z = np.load(p); q.update(images=len(z["keys"]), shape=list(z["F"].shape), keys_sha256=lc.sha_text(z["keys"]))
        o["features"][p.relative_to(W).as_posix()] = q
    (cm.RES / "features.json").write_text(json.dumps(o, indent=1)); print("HASHES_DONE", len(f), "files")


if __name__ == "__main__": globals()[STAGE](*sys.argv[2:])
