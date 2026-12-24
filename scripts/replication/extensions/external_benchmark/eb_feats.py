"""A85 steps 1 and 3: data checks and label-free features.
    python eb_feats.py lists                       CPU: images and units found per collection -> lists.json
    python eb_feats.py phash                       CPU: perceptual hashes; near-duplicates between the tests and ISIC 2019 -> near_duplicates.json
    python eb_feats.py gpucheck                    GPU: this file against the stored features of A77, A78 and A84
    python eb_feats.py vit_train w|crop            GPU: ViT-B/16 (A78) blocks of the bias-0 images that A78 did not need, and the lesion crops
    python eb_feats.py test <collection>           GPU: masks, whole-image blocks and lesion crops of one collection on both encoders
    python eb_feats.py hashes                      CPU: features.json
ViT-B/16 lesion crop: the recipe of armv3 (class token and mean patch token after the final normalisation, mean of the last four layers, mean of 8 dihedral views) on the ViT."""
import os, sys
STAGE = sys.argv[1] if __name__ == "__main__" else ""
if STAGE in ("lists", "phash", "hashes"): os.environ["CUDA_VISIBLE_DEVICES"] = ""
CUDA = os.environ.get("CUDA_VISIBLE_DEVICES")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); import eb; cm, Q, lc, N, ROOT = eb.cm, eb.Q, eb.lc, eb.N, eb.ROOT; REP = lc.REP
if CUDA is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
WORKERS = int(os.environ.get("EB_WORKERS", 6))
def save(p, o): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o, indent=1))
def paths(*n): sys.path[:0] = [str(REP / p) for p in ("arm_v3", "p27_padufes", "final", "v17")] + [str(ROOT / "src"), str(eb.EXT / "same_encoder"), str(eb.EXT / "natural19")]; return [__import__(q) for q in n]


def lists():
    o = {}
    for c, (f, _, u, n) in eb.COLL.items(): t = eb.test_list(c); k, load = eb.loader(c); h = {i: lc.sha_file(p) for i, p in eb.files_of(c).items()}; o[c] = {"list": f, "list_sha256": lc.sha_file(eb.LISTS / f), "images_in_list": n, "images_found": len(k), "missing": sorted(set(t.image) - set(k)) if len(k) > n // 2 else "collection not on the machine", "unit": u or "image", "units": int(t.unit.nunique()), "identical_files": len(h) - len(set(h.values())), "files_sha256": lc.sha_text([f"{i} {h[i]}" for i in k])}
    a, b = (eb.test_list(f"Derm7pt-{q}") for q in "DC"); o["cases_in_both_Derm7pt_lists"] = len(set(a.unit) & set(b.unit)); save(eb.RES / "lists.json", o); print(json.dumps(o, indent=1))


def _ph(a):
    i, p = a; return i, eb.phash(lc.clean_image(p))


def phash():
    from concurrent.futures import ProcessPoolExecutor; S = eb.split_sets(); tv = set(S["train"].image) | set(S["val"].image); I = {p.stem: p for p in (N.PRIV / "images").iterdir()}; o = {"threshold": eb.HAMMING, "isic2019_images_compared": len(I), "of_them_training_or_validation": len(tv), "collections": {}}; flag = {}
    with ProcessPoolExecutor(11) as ex:
        k, H = zip(*ex.map(_ph, I.items(), chunksize=64)); H = np.stack(H); s = np.isin(k, list(tv))
        for c in eb.COLL:
            F = eb.files_of(c)
            if len(F) <= eb.COLL[c][3] // 2: o["collections"][c] = "not on the machine"; continue
            t, T = zip(*ex.map(_ph, F.items(), chunksize=32)); D = eb.distances(np.stack(T), H); a, b = D[:, s].min(1), D.min(1); flag[c] = [t[j] for j in np.flatnonzero(b <= eb.HAMMING)]
            o["collections"][c] = {"images": len(t), "near_training_or_validation": int((a <= eb.HAMMING).sum()), "near_any_isic2019": int((b <= eb.HAMMING).sum()), "smallest_distance": int(b.min()), "images_by_distance": {str(q): int((b == q).sum()) for q in range(0, 13)}}
            pd.DataFrame({"image": t, "distance": b, "nearest": [k[j] for j in D.argmin(1)]}).to_csv(eb.PRIV / f"phash_{c}.csv", index=False)
    save(eb.PRIV / "near_duplicates_flagged.json", flag); save(eb.RES / "near_duplicates.json", o); print(json.dumps(o, indent=1))


# ------------------------------------------------------------------ GPU
def extract(o, keys, load, tensor, fn, batch):
    """fn(batch of input tensors on the GPU) -> (b, ...) features; written as float16 with their keys."""
    import torch; keys = list(keys); assert len(set(keys)) == len(keys)
    if o.exists() or not keys: print("exists" if keys else "nothing missing:", o.name, flush=True); return
    class DS(torch.utils.data.Dataset):
        def __len__(s): return len(keys)
        def __getitem__(s, i): return tensor(load(keys[i])), i
    F, seen, t0 = None, np.zeros(len(keys), int), time.time()
    with torch.inference_mode():
        for b, (x, ix) in enumerate(torch.utils.data.DataLoader(DS(), batch_size=batch, num_workers=WORKERS, pin_memory=True)):
            f = fn(x.cuda(non_blocking=True)); assert torch.isfinite(f).all(); f = f.float().cpu().numpy().astype(np.float16); F = np.zeros((len(keys), *f.shape[1:]), np.float16) if F is None else F; F[ix.numpy()] = f; seen[ix.numpy()] += 1
            if b % 100 == 0: print(o.name, b * batch, "/", len(keys), f"{time.time() - t0:.0f}s", flush=True)
    assert (seen == 1).all() and np.isfinite(F).all(); o.parent.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); np.savez(t, keys=np.array(keys, dtype=str), F=F); os.replace(t, o); print("FEAT_DONE", o.name, F.shape, f"{time.time() - t0:.0f}s", flush=True)


def vit():
    """(tensor, whole-image function, lesion-crop function) of A78's torchvision ViT-B/16."""
    import torch; se, F17 = paths("se", "v17feat"); assert Path(se.__file__).resolve() == eb.EXT / "same_encoder/se.py"; E = se.encoder("B1k"); m = E[0].cuda(); assert not any(p.requires_grad for p in m.parameters()); blocks, ln = m.encoder.layers, m.encoder.ln
    def crop(x):
        cap = []; H = [b.register_forward_hook(lambda mod, i, o: cap.append(ln(o))) for b in list(blocks)[-4:]]
        try: v = F17.views(x); g = m(v.flatten(0, 1)); assert len(cap) == 4 and torch.equal(cap[-1][:, 0], g); a = torch.stack(cap).mean(0); return torch.cat([a[:, 0], a[:, 1:].mean(1)], 1).float().view(len(x), 8, -1).mean(1)
        finally: [h.remove() for h in H]
    return (lambda a: se.C.eval_tensor(Image.fromarray(np.ascontiguousarray(a)))), (lambda x: se.view_features(E, x).mean(1)), crop


def panderm():
    import torch; armv3, F17 = paths("armv3", "v17feat"); m, tf = armv3._encoder(); cap = {}; assert len(m.blocks) == 24
    def w(x):                                                                       # the lines of pdfeat.run
        H = [m.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].float().mean(1))) for l in (15, 18, 21)]
        try: v = F17.views(x); g = m.forward_features(v.flatten(0, 1), is_train=False).float(); return torch.stack([cap[l] for l in (15, 18, 21)] + [g], 1).view(len(x), 8, 4, -1).mean(1)
        finally: [h.remove() for h in H]
    return (lambda a: tf(Image.fromarray(np.ascontiguousarray(a)))), w, (lambda x: sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8)


def ring(load, M):
    import armv7; return lambda i: np.asarray(armv7.ring_zoom(load(i), M[i]))


def vit_train(what):
    """The same audited arrays, masks and disc places as A84's crops (cm_feats.crop_inputs)."""
    import cm_feats as CF; tensor, w, crop = vit(); I, M = CF.crop_inputs("ISIC2019"); paths(); S = eb.split_sets(); f = Q.n19_feasible(True); ids = [i for p in ("train", "val") for i in S[p].image if i in f]; old, new = eb.vit_dirs()
    for v in eb.VIEWS:
        load = I[v][1]
        if what == "w": have = set(np.load(old / f"B1k_n19_{v}.npz")["keys"].astype(str)); extract(new / f"train_w_{v}.npz", [i for i in ids if i not in have], load, tensor, w, 32)
        else: extract(new / f"train_crop_{v}.npz", ids, ring(load, M), tensor, crop, 32)
    print("VIT_TRAIN_DONE", what, flush=True)


def masks(c, keys, load):
    """A84's U-Net code (P27.masks).  It replaces an empty mask by a full one; here a full mask means `no lesion found` and becomes empty, so that ring_zoom returns the whole image (protocol, section 3)."""
    import types; P27, Z = paths("evaluate", "n19_prep"); assert lc.sha_file(Z.UNET) == Z.UNET_SHA; real = P27.Image; P27.Image = types.SimpleNamespace(open=lambda p: Image.fromarray(load(name[Path(p).stem])), BILINEAR=Image.BILINEAR); name = {f"k{j}": i for j, i in enumerate(keys)}
    try: M = P27.masks(pd.DataFrame({"img_id": list(name)}))
    finally: P27.Image = real
    e = M.reshape(len(M), -1).all(1); M = M.copy(); M[e] = 0; o = eb.PRIV / f"test/{c}_masks224.npz"; o.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(o, keys=np.array(keys, dtype=str), M=M, empty=e); print("MASKS_DONE", c, len(M), "without a lesion mask:", int(e.sum()), "mean area", round(float(M.mean()), 3), flush=True); return dict(zip(keys, M))


def test(c):
    keys, load = eb.loader(c); assert len(keys) > eb.COLL[c][3] // 2, f"{c} is not on the machine"; M = masks(c, keys, load)
    for e, make in (("PD", panderm), ("VIT", vit)):
        tensor, w, crop = make(); extract(eb.PRIV / f"test/{c}_{e}_w.npz", keys, load, tensor, w, 12); extract(eb.PRIV / f"test/{c}_{e}_crop.npz", keys, ring(load, M), tensor, crop, 12)
    print("TEST_DONE", c, flush=True)


def gpucheck():
    """24 ISIC 2019 images: this file's whole-image blocks, lesion crops and masks against the stored ones of A77, A78 and A84."""
    import torch, cm_feats as CF; I, M = CF.crop_inputs("ISIC2019"); k = [str(i) for i in np.load(eb.vit_dirs()[0] / "B1k_n19_clean.npz")["keys"][::700]][:24]; load = I["clean"][1]; o = {}
    def got(z, ids): z = np.load(z); j = {q: n for n, q in enumerate(z["keys"].astype(str))}; return z["F"][[j[i] for i in ids]].astype(float)
    for e, make in (("PD", panderm), ("VIT", vit)):
        t, w, crop = make()
        with torch.inference_mode(): a = w(torch.stack([t(load(i)) for i in k]).cuda()).float().cpu().numpy().astype(np.float16).astype(float); c = crop(torch.stack([t(ring(load, M)(i)) for i in k]).cuda()).float().cpu().numpy().astype(np.float16).astype(float)
        r = lambda x, y: float(np.abs(x - y).max() / np.abs(y).max()); o[f"{e} whole image"] = r(a, got(N.PRIV / "pd/n19_clean.npz" if e == "PD" else eb.vit_dirs()[0] / "B1k_n19_clean.npz", k))
        if e == "PD": o["PD lesion crop"] = r(c, got(cm.PRIV / "crop/ISIC2019_clean.npz", k))
        else: o["VIT lesion crop shape"] = list(c.shape)
    k2 = [i for i in k if i in M]; m = masks("check", k2, load); o["mask pixels that differ"] = int(sum((m[i] != np.asarray(M[i])).sum() for i in k2 if not np.asarray(M[i]).all())); (eb.PRIV / "test/check_masks224.npz").unlink(); o["largest relative difference allowed"] = 0.005; o["ok"] = all(v < .005 for q, v in o.items() if q.endswith("image") or q == "PD lesion crop") and o["mask pixels that differ"] < 100; save(eb.RES / "gpucheck.json", o); print("GPUCHECK", json.dumps(o), flush=True); assert o["ok"]


def hashes():
    """Every feature file that the fits and the scoring read."""
    a, b = eb.vit_dirs(); P = {"train": sorted({p for e in eb.ENCODERS for v in eb.w_files(e).values() for p in v if p.exists()} | {cm.PRIV / f"crop/ISIC2019_{v}.npz" for v in eb.VIEWS} | set(b.glob("train_*.npz")) | {N.PRIV / "table.csv", cm.PRIV / "n19x/table.csv"} | {N.TRAPS / f"{p}_bias_0_1.csv" for p in ("train", "val")}), "test": sorted((eb.PRIV / "test").glob("*.npz"))}; o = {"utc": time.strftime("%F %H:%M", time.gmtime())}
    for s, f in P.items():
        o[s] = {}
        for p in f:
            q = {"sha256": lc.sha_file(p)}
            if p.suffix == ".npz": z = np.load(p); q.update(images=len(z["keys"]), keys_sha256=lc.sha_text(z["keys"])); q.update({"shape": list(z["F"].shape)} if "F" in z else {"without_a_lesion_mask": int(z["empty"].sum())})
            o[s][str(p)] = q
    save(eb.RES / "features.json", o); print("HASHES_DONE", {s: len(o[s]) for s in P})


if __name__ == "__main__": globals()[STAGE](*sys.argv[2:])
