"""v13 blocks G and R in one DermFM-Zero forward pass (docs/PREREGISTRATION_V13.md).  Run in the pinned fork:
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe HF_HUB_OFFLINE=1 python <this> {check|ham|pad|bcn}
G = model.encode_image (use_prehead_features, 1024-d pooled; the official LP path, fp32, their eval transform: Resize 256 /
CenterCrop 224 / mean = sd = 0.5).  R from the 196 x 1024 patch tokens of the same pass (contrast.py).
Output /workspace/data/v13/{set}.npz: keys, G (float32), R, Rs (float64 -> float32), valid, n_les, n_ref, fallback, cov_mean."""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, os.getcwd())
import contrast as K
E7 = Path("/workspace/data/p1_dermfmzero/lp"); W = Path("/workspace/data/v13"); MODEL = "open_clip_hf-hub:redlessone/DermFM-Zero"
HAMSEG = Path("/workspace/data/ham_seg/HAM10000_segmentations_lesion_tschandl")
BCNIMG = Path("/workspace/data/p26_panderm/bcn/BCN20000/images"); BCNMASK = Path("/workspace/data/p26_panderm/masks224.npz")


def e7_meta(ds):
    d = pd.read_csv(E7 / f"linear_probe/{ds}/meta.csv"); d["key"] = d.image_path.map(lambda p: Path(p).name)
    d["file"] = d.image_path.map(lambda p: str(E7 / p.replace("data/", "", 1))); assert d.key.is_unique; return d


def model():
    from models import get_encoder
    import open_clip
    assert "/third_party/DermFM-Zero/" in open_clip.__file__, open_clip.__file__
    m, tf = get_encoder(MODEL); m = m.cuda().eval()
    assert m.visual.use_prehead_features and not m.visual.l2_normalize
    return m, tf


def token_order_check(m, tf):
    """Before the transformer: altering only the top-right 16 x 16 pixel block changes only patch token 13 (row-major)."""
    x = torch.zeros(1, 3, 224, 224, device="cuda"); y = x.clone(); y[..., 0:16, 208:224] = 1.0
    with torch.inference_mode():
        a, _ = m.visual.trunk.patch_embed(x, dynamic_size=True); b, _ = m.visual.trunk.patch_embed(y, dynamic_size=True)
    d = (a - b).abs().sum(-1)[0]; nz = torch.nonzero(d > 1e-6).flatten().tolist(); assert nz == [13], nz; return nz


def sources(name):
    """(keys, files, mask loader key -> (native binary mask, fallback flag))."""
    if name in ("ham", "pad"):
        d = e7_meta("HAM-official-7-lp" if name == "ham" else "pad-lp")
        if name == "ham":
            def ml(k):
                m = np.asarray(Image.open(HAMSEG / f"{Path(k).stem}_segmentation.png").convert("L")) > 127; return m, bool(m.sum() == 0)
        else:
            M = np.load(W / "pad_e7_masks224.npy"); fb = pd.read_csv(W / "pad_e7_masks224.csv"); assert list(fb.key) == list(d.key)
            pos = {k: i for i, k in enumerate(d.key)}; FB = dict(zip(fb.key, fb.fallback))
            def ml(k):
                im = Image.open(E7 / "linear_probe/pad-lp/images" / k); w, h = im.size
                m = np.asarray(Image.fromarray(M[pos[k]] * 255).resize((w, h), Image.NEAREST)) > 127; return m, bool(FB[k])
        return list(d.key), list(d.file), ml
    if name == "bcn":
        import pandas as pd2
        Mb = dict(np.load(BCNMASK)); keys = sorted(Mb)
        def ml(k):
            im = Image.open(BCNIMG / k); w, h = im.size; m0 = Mb[k]
            return np.asarray(Image.fromarray((m0 > 0).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127, bool(m0.sum() == 0)
        return keys, [str(BCNIMG / k) for k in keys], ml
    raise ValueError(name)


class DS(torch.utils.data.Dataset):
    def __init__(self, keys, files, ml, tf): self.k, self.f, self.ml, self.tf, self.mt = keys, files, ml, tf, K.mask_transform()
    def __len__(self): return len(self.k)
    def __getitem__(self, i):
        m, fb = self.ml(self.k[i])
        return self.tf(Image.open(self.f[i]).convert("RGB")), torch.as_tensor(K.mask_coverage(m, self.mt)), fb, i


def run(name):
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ["HF_HUB_OFFLINE"] = "1"
    m, tf = model(); token_order_check(m, tf); keys, files, ml = sources(name)
    dl = torch.utils.data.DataLoader(DS(keys, files, ml, tf), batch_size=64, num_workers=3, pin_memory=True)
    n = len(keys); G = np.zeros((n, 1024), np.float32); R = np.zeros((n, 1024), np.float32); Rs = np.zeros_like(R)
    valid = np.zeros(n, bool); nl = np.zeros(n, int); nr = np.zeros(n, int); fbk = np.zeros(n, bool); cm = np.zeros(n)
    t0 = time.time()
    with torch.inference_mode():
        for b, (x, cov, fb, ix) in enumerate(dl):
            x = x.cuda(non_blocking=True); e = m.encode_image(x).float(); p, tok = m.visual(x)
            assert torch.equal(e, p.float())
            for j, i in enumerate(ix.tolist()):
                r, rs, v, a, c = K.r_features(tok[j].float(), cov[j].numpy(), keys[i], bool(fb[j]))
                G[i] = p[j].cpu().numpy(); R[i] = r.cpu().numpy(); Rs[i] = rs.cpu().numpy()
                valid[i], nl[i], nr[i], fbk[i], cm[i] = v, a, c, bool(fb[j]), float(cov[j].mean())
            if b % 20 == 0: print(name, b * 64, "/", n, f"{time.time() - t0:.0f}s", flush=True)
    assert np.isfinite(G).all() and np.isfinite(R).all()
    np.savez(W / f"{name}.npz", keys=np.array(keys), G=G, R=R, Rs=Rs, valid=valid, n_les=nl, n_ref=nr, fallback=fbk, cov_mean=cm)
    info = {"set": name, "n": n, "valid": int(valid.sum()), "fallback": int(fbk.sum()), "seconds": time.time() - t0,
            "keys_sha1": hashlib.sha1("\n".join(keys).encode()).hexdigest(), "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
    json.dump(info, open(W / f"{name}.json", "w")); print("V13GR_DONE", info, flush=True)


def check():
    """64 training images per dataset: G from this pass == the official extract_features_from_dataloader path."""
    from panderm_model.downstream.extract_features import extract_features_from_dataloader
    from datasets.derm_data import Derm_Dataset
    import types
    m, tf = model(); out = {"token_order": token_order_check(m, tf)}
    for ds in ("HAM-official-7-lp", "pad-lp"):
        d = e7_meta(ds); d = d[d.split == "train"].head(64).reset_index(drop=True)
        dd = Derm_Dataset(df=d.assign(split="test")[["image_path", "label", "split"]], root="../", image_key="image_path", test=True, transforms=tf)
        args = types.SimpleNamespace(model=MODEL, batch_size=32)
        off = extract_features_from_dataloader(args, m, torch.utils.data.DataLoader(dd, batch_size=32, shuffle=False))
        X = torch.stack([tf(Image.open(f).convert("RGB")) for f in d.file]).cuda()
        with torch.inference_mode(): p, tok = m.visual(X)
        o = off["embeddings"] if isinstance(off, dict) else off
        o = torch.as_tensor(np.asarray(o)).float()
        out[ds] = {"max_abs_diff": float((o - p.float().cpu()).abs().max()), "labels_match": bool(np.array_equal(np.asarray(off["labels"]), d.label.to_numpy())) if isinstance(off, dict) and "labels" in off else None,
                   "unique": int(d.key.nunique()), "finite": bool(torch.isfinite(tok).all())}
    json.dump(out, open(W / "check.json", "w"), indent=1); print("V13CHECK", out, flush=True)


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else run(sys.argv[1])
