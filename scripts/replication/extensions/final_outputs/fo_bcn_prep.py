"""A80 Part 2, inputs of the nine-class refit.   python fo_bcn_prep.py images | gpu
BCN table and splits: results/v7l_p1/e0_manifest.csv.gz (committed copy of PanDerm's table and the lesion-disjoint folds).  Images: ISIC 2019, as already on this machine; missing ones read one by one from the official archive.
Masks: arms.masks (unchanged) with A74's retrained U-Net.  Features: the unchanged functions of the earlier studies, v7l_p1/feats.py (one-view probe feature), final/pdfeat.py (W blocks) and armv7.ring_zoom + armv3 (zoom blocks)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
if sys.argv[1:] == ["images"]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
W = DATA / "p26_panderm/bcn/BCN20000"; FE = DATA / "v7l_p1"; N19 = DATA / "natural19/images"; HLI = DATA / "hair_location/images"; NEW = DATA / "bcn_images"


def table():
    d = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz"); assert len(d) == 12413 and d.image.is_unique; return d.rename(columns={"released": "split"})


def images():
    from concurrent.futures import ThreadPoolExecutor
    import io, zipfile
    sys.path.insert(0, str(EXT / "hair_location")); import hl_prep as HP
    d = table(); NEW.mkdir(exist_ok=True); find = lambda i: next((p / f"{i}.jpg" for p in (N19, HLI, NEW) if (p / f"{i}.jpg").exists()), None); miss = [i for i in d.isic_id if find(i) is None]; got = 0; print("missing", len(miss), flush=True)
    if miss:
        with zipfile.ZipFile(io.BufferedReader(HP.Remote(), 1 << 20)) as z: inf = {Path(q.filename).stem.replace("_downsampled", ""): q for q in z.infolist() if q.filename.lower().endswith(".jpg")}
        HP.IMG = NEW
        with ThreadPoolExecutor(24) as ex: got = sum(ex.map(HP._fetch, [inf[i] for i in miss]))
    (W / "images").mkdir(parents=True, exist_ok=True)
    for n, i in zip(d.image, d.isic_id):
        q = W / "images" / n
        if not q.exists(): q.symlink_to(find(i))
    d.to_csv(W / "bcn20000.csv", index=False); print("IMAGES_DONE", len(d), "fetched", len(miss), "bytes", got, flush=True)


def gpu():
    import time, torch; sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import common as C, feats as FT, armv3, armv7
    from PIL import Image; from concurrent.futures import ProcessPoolExecutor
    assert Path(C.__file__).resolve().parent == ROOT / "scripts/replication/v7l_p1"; d = C.load_df(); assert (d.image == table().image).all(); names = list(d.image)
    if not (C.W / "masks224.npz").exists(): FT.masks()
    M = dict(np.load(C.W / "masks224.npz")); torch.cuda.empty_cache()
    if not (FE / "disc_table.csv").exists():
        import multiprocessing as mp
        with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as ex: P = list(ex.map(FT._place, [(n, M[n]) for n in names], chunksize=64))
        t = pd.DataFrame({"image": names, "ox": [p[0][0] for p in P], "oy": [p[0][1] for p in P], "ix": [p[1][0] for p in P], "iy": [p[1][1] for p in P], "out_achieved": [p[2] for p in P], "in_achieved": [p[3] for p in P], "empty": [bool(M[n].all()) for n in names]}); t["feasible"] = (t.out_achieved <= .02) & (t.in_achieved >= .95); t.to_csv(FE / "disc_table.csv", index=False)
    t = pd.read_csv(FE / "disc_table.csv"); print("PLACED feasible", int(t.feasible.sum()), "of", len(t), "empty", int(t["empty"].sum()), "(earlier machine: 12131)", flush=True); f = t[t.feasible]
    if not (FE / "lp.npy").exists(): FT.lp()
    import location as LOC; sys.path.insert(0, str(REP_FINAL := ROOT / "scripts/replication/final")); import pdfeat as P; assert Path(P.__file__).resolve() == REP_FINAL / "pdfeat.py"; xy = {v: {n: (x, y) for n, x, y in zip(f.image, f[v[0] + "x"], f[v[0] + "y"])} for v in ("outside", "inside")}; raw = lambda n: np.asarray(Image.open(C.IMG / n).convert("RGB"))
    make = {"bcn": raw, "bcnloc_outside": lambda n: LOC.render(n, xy["outside"][n]), "bcnloc_inside": lambda n: LOC.render(n, xy["inside"][n])}; keys = {"bcn": names, "bcnloc_outside": list(f.image), "bcnloc_inside": list(f.image)}; P.loaders = lambda s: (keys[s], make[s])
    class Z(torch.utils.data.Dataset):
        def __init__(s, k): s.k = k
        def __len__(s): return len(keys[s.k])
        def __getitem__(s, i): n = keys[s.k][i]; return s.tf(armv7.ring_zoom(make[s.k](n), M[n]))
    for s in ("bcn", "bcnloc_inside", "bcnloc_outside"):
        P.run(s); o = FE / f"zoom_{s}.npy"
        if o.exists(): continue
        m, tf = armv3._encoder(); z = Z(s); z.tf = tf; out = []; t0 = time.time()
        with torch.inference_mode():
            for x in torch.utils.data.DataLoader(z, batch_size=64, num_workers=8, pin_memory=True): x = x.cuda(non_blocking=True); out.append((sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8).float().cpu().numpy())
        out = np.concatenate(out).astype(np.float16); assert out.shape == (len(z), 2048) and np.isfinite(out).all(); np.save(o, out); print("ZOOM_DONE", s, out.shape, f"{time.time() - t0:.0f}s", flush=True)
    print("BCN_GPU_DONE", flush=True)


if __name__ == "__main__": globals()[sys.argv[1]]()
