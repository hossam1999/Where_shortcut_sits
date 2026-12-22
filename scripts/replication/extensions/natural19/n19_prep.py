"""A77 steps 0 and 2: data checks, masks, placements, render audit, features.  Labels are used only for the registered split checks and the disc assignment counts.
    python n19_prep.py data      CPU: archive against docs/DATA_MANIFEST.md, extraction of the images used, every assertion of section 2, counts
    python n19_prep.py clean     GPU: pdfeat (W blocks) of every image used, unmodified; the array hash of each input is recorded
    python n19_prep.py masks     GPU: P27.masks (unchanged) for training and validation images
    python n19_prep.py place     CPU: placements, feasibility, audit of every render (zero tolerance), hashes
    python n19_prep.py discs     GPU: pdfeat of disc inside and disc outside; every input is checked against its audited hash
    python n19_prep.py check     CPU: the clean inputs equal the audited arrays; feature hashes"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
if STAGE in ("data", "place", "check"): os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["OMP_NUM_THREADS"] = "1"
import hashlib, json, re, subprocess, time, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import n19 as N; lc = N.lc
IMG = N.PRIV / "images"; ZIP = N.PRIV / "dl/input.zip"; WORKERS = int(os.environ.get("N19_WORKERS", 5)); UNET = Path("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt"); UNET_SHA = "e382ae8c7bf45d094f7c44a48c57cc5f65c9004e24e3375f7c0f5eda2d48626c"


def save(n, o): (N.PRIV / n).write_text(json.dumps(o, indent=1, default=str)); print(n, json.dumps(o, default=str)[:3000], flush=True)


def _extract(names):
    with zipfile.ZipFile(ZIP) as z:
        for n in names:
            i = Path(n).stem.replace("_downsampled", ""); t = IMG / f"{i}.tmp"; t.write_bytes(z.read(n)); t.rename(IMG / f"{i}.jpg")          # z.read checks the CRC
    return len(names)


def manifest_listing(infos):
    """Listing hash of docs/DATA_MANIFEST.md (path<TAB>bytes, sorted by path) for the archive's files and the two tables."""
    L = [(f"isic2019/{i.filename}", i.file_size) for i in infos if not i.is_dir()] + [(f"isic2019/{f}", (N.PRIV / "dl" / f).stat().st_size) for f in ("ISIC_2019_Training_GroundTruth.csv", "ISIC_2019_Training_Metadata.csv")]
    t = [f"{p}\t{s}" for p, s in sorted(L)]
    return len(L), sum(s for _, s in L), {hashlib.sha256(("\n".join(t) + e).encode()).hexdigest() for e in ("", "\n")}


def data():
    assert subprocess.run(["git", "-C", str(N.PRIV / "traps"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == N.TRAPS_COMMIT; S = {q: N.split_set(*q) for q in N.SETS}; ep = N.epvt_scores()
    for b in ("1", "0.9"): N.check_epvt(b, S[(b, 1)]["test"], ep)
    les = N.lesions(); rows = []
    for (b, k), D in S.items():
        tr = D["train"]; tl = {les.get(i) for i in tr.image if not pd.isna(les.get(i, np.nan))}; te = D["test"]; tg = [les.get(i, np.nan) for i in te.image]
        rows.append({"set": N.name(b, k), **{f"{p}_images": len(d) for p, d in D.items()}, **{f"{p}_melanoma": int(d.label.sum()) for p, d in D.items()}, **{f"train_{a}": int(tr[a].sum()) for a in N.ARTS}, "test_without_lesion_id": int(pd.isna(pd.Series(tg)).sum()), "test_images_whose_lesion_is_in_training": int(sum(g in tl for g in tg if not pd.isna(g)))})
    z0 = N.split_table("test", "0", 1); un = {q: int((~z0.image.isin(set(S[q]["train"].image) | set(S[q]["val"].image))).sum()) for q in (("1", 1), ("0.9", 1))}
    tv = sorted(set().union(*(set(D[p].image) for D in S.values() for p in ("train", "val")))); used = sorted(set(tv) | set().union(*(set(D["test"].image) for D in S.values())) | set(z0.image))
    zf = zipfile.ZipFile(ZIP); inf = zf.infolist(); n, by, sh = manifest_listing(inf); row = next(l for l in open(N.ROOT / "docs/DATA_MANIFEST.md") if l.startswith("| ISIC 2019 training images")); c = [q.strip().strip("`") for q in row.split("|")]; man = {"files": int(c[-4]), "bytes": int(c[-3]), "sha256": c[-2]}
    ok = {"files": n == man["files"], "bytes": by == man["bytes"], "listing_sha256": man["sha256"] in sh}; print("MANIFEST", n, by, sh, man, ok, flush=True); assert ok["files"] and ok["bytes"], "the archive differs from docs/DATA_MANIFEST.md"
    fn = {Path(i.filename).stem.replace("_downsampled", ""): i.filename for i in inf if i.filename.lower().endswith(".jpg")}; miss = [i for i in used if i not in fn]; assert not miss, miss[:5]
    IMG.mkdir(exist_ok=True); todo = [fn[i] for i in used if not (IMG / f"{i}.jpg").exists()]
    with ProcessPoolExecutor(WORKERS) as ex: list(ex.map(_extract, [todo[i:i + 200] for i in range(0, len(todo), 200)]))
    assert all((IMG / f"{i}.jpg").stat().st_size == zf.getinfo(fn[i]).file_size for i in used); pd.DataFrame({"image": used}).assign(trainval=lambda d: d.image.isin(set(tv))).to_csv(N.PRIV / "used.csv", index=False)
    pd.DataFrame(rows).to_csv(N.PRIV / "counts.csv", index=False); save("prep_data.json", {"sets": rows, "unbiased_check_images": {N.name(*q): v for q, v in un.items()}, "images_used": len(used), "train_or_validation_images": len(tv), "manifest": ok, "epvt_ids_and_labels_equal": True, "no_image_in_two_parts": True})


def used(): d = pd.read_csv(N.PRIV / "used.csv", dtype={"image": str}); return d.image.tolist(), d.image[d.trainval].tolist()


def read(i): return lc.clean_image(IMG / f"{i}.jpg")


def _gpu():
    import torch; assert torch.cuda.is_available(); torch.cuda.init(); sys.path[:0] = [str(lc.REP / "p27_padufes"), str(lc.REP / "final"), str(lc.ROOT / "src")]; import pdfeat, v17feat     # noqa: F401
    lc.check_modules("pdfeat", "v17feat"); pdfeat.OUT = N.PRIV / "pd"; pdfeat.OUT.mkdir(exist_ok=True); return pdfeat


def clean():
    P = _gpu(); names, _ = used(); d = N.PRIV / "clean_sha"; d.mkdir(exist_ok=True)
    def load(i):
        a = read(i)
        with open(d / f"{os.getpid()}.txt", "a") as f: f.write(f"{i} {lc.sha_array(a)}\n")
        return a
    P.loaders = lambda n: (names, load); P.run("n19_clean"); print("CLEAN_DONE", flush=True)


def masks():
    import types, torch; from PIL import Image; assert torch.cuda.is_available() and lc.sha_file(UNET) == UNET_SHA; sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as P27; lc.check_modules("evaluate"); _, tv = used(); ix = {i: j for j, i in enumerate(tv)}; fut = {}; ex = ThreadPoolExecutor(WORKERS)
    def opened(p):                                                                  # P27.masks is unchanged; it reads our clean arrays, decoded ahead by threads
        j = ix[Path(p).stem]
        for q in range(j, min(j + 96, len(tv))):
            if q not in fut: fut[q] = ex.submit(read, tv[q])
        a = fut[j].result(); fut[j] = None; return Image.fromarray(a)
    P27.Image = types.SimpleNamespace(open=opened, BILINEAR=Image.BILINEAR); M = P27.masks(pd.DataFrame({"img_id": tv})); assert M.shape == (len(tv), 224, 224); np.save(N.PRIV / "masks224.npy", M)
    print("MASKS_DONE", M.shape, "empty:", int(M.reshape(len(M), -1).all(1).sum()), "mean area", round(float(M.mean()), 4), flush=True)


def _place(a):
    """Placement, then (if feasible) both renders on the clean array: pixels changed outside the footprint or not black inside it, and the hash of each array."""
    i, mask = a; r, ok = lc.place(mask, i); x = read(i); o = {"image": i, "feasible": ok, **r, "bad": 0, "sha_clean": lc.sha_array(x), "h": x.shape[0], "w": x.shape[1]}
    if ok:
        q = __import__("types").SimpleNamespace(**r)
        for v in lc.POS: xy = lc.xy_of(q, v); b = _P27.render(x, xy); fp = _M.St.disc_footprint(x.shape, xy); o["bad"] += int(((b != x).any(2) & ~fp).sum()) + int(b.shape != x.shape) + int((b[fp] != 0).any()); o["sha_" + v] = lc.sha_array(b)
    return o


def place():
    global _M, _P27
    _M = lc.cpu_mods(); sys.path.insert(0, str(lc.REP / "p27_padufes")); import evaluate as _P27; lc.check_modules("evaluate"); import multiprocessing as mp
    _, tv = used(); M = np.load(N.PRIV / "masks224.npy"); assert len(M) == len(tv)
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("fork")) as ex: d = pd.DataFrame(list(ex.map(_place, zip(tv, M), chunksize=16)))
    assert int(d.bad.sum()) == 0, f"render audit failed: {int(d.bad.sum())}"; d.to_csv(N.PRIV / "table.csv", index=False); f = set(d.image[d.feasible]); S = {}
    for b, k in N.SETS: D = N.split_set(b, k); S[N.name(b, k)] = {p: {"kept": int(D[p].image.isin(f).sum()), "kept_melanoma": int(D[p].label[D[p].image.isin(f)].sum()), "removed": int((~D[p].image.isin(f)).sum())} for p in ("train", "val")}
    e = d.empty_mask; save("prep_place.json", {"train_or_validation_images": len(d), "empty_mask": int(e.sum()), "outside_not_feasible": int((~e & (d.ach_out > .02)).sum()), "inside_not_feasible": int((~e & (d.ach_in < .95)).sum()), "feasible": int(d.feasible.sum()), "sets": S,
        "render_audit": {"renders": 2 * int(d.feasible.sum()), "changed_pixels_outside_footprint": int(d.bad.sum())}, "sha256": {"masks224": lc.sha_file(N.PRIV / "masks224.npy"), "placements": lc.sha_text(d[["image", "feasible", "ox", "oy", "ix", "iy"]].astype(str).agg(",".join, axis=1))}}); print("PLACE_DONE", flush=True)


def discs():
    P = _gpu(); import evaluate as P27; lc.check_modules("evaluate"); d = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); d = d[d.feasible]; R = {q.image: q for q in d.itertuples()}; names = list(d.image)
    def loader(v):
        def load(i):
            b = P27.render(read(i), lc.xy_of(R[i], v))
            if lc.sha_array(b) != getattr(R[i], "sha_" + v): raise RuntimeError(f"{i} {v}: input differs from the audited array")
            return b
        return load
    P.loaders = lambda n: (names, loader(n.split("_", 1)[1]))
    for v in lc.POS: P.run(f"n19_{v}")
    print("DISCS_DONE", flush=True)


def check():
    names, tv = used(); h = {}
    for f in (N.PRIV / "clean_sha").glob("*.txt"):
        for l in open(f): i, s = l.split(); assert h.setdefault(i, s) == s, f"{i}: two different clean arrays"
    d = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); assert set(h) == set(names) and all(h[i] == s for i, s in zip(d.image, d.sha_clean)), "a clean input differs from the audited array"; st = N.Store.load(); f = d.image[d.feasible].tolist(); assert list(st.F["clean"][0]) == names and all(list(st.F[v][0]) == f for v in lc.POS)
    save("prep_feats.json", {"clean_images": len(names), "disc_images_per_position": len(f), "clean_inputs_equal_audited_arrays": len(d), "clean_inputs_sha256": lc.sha_text(f"{i} {h[i]}" for i in names), "sha256": {v: lc.sha_file(N.PRIV / f"pd/n19_{v}.npz") for v in ("clean",) + lc.POS}}); print("CHECK_DONE", flush=True)


if __name__ == "__main__": {"data": data, "clean": clean, "masks": masks, "place": place, "discs": discs, "check": check}[STAGE]()
