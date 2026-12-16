"""v11 block G: frozen DermLIP ViT-B/16 whole-image embedding, extracted with the Derm1M reference pipeline (E7 gate code path):
models.get_encoder('open_clip_hf-hub:redlessone/DermLIP_ViT-B-16') -> (model, eval_transform = Resize 256, CenterCrop 224, ImageNet
norm as in Derm1M builder.get_eval_transforms), panderm_model.downstream.extract_features.extract_features_from_dataloader
(model.encode_image, unnormalised 512-d). One standard full-image view, no TTA. Images loaded as Derm_Dataset does
(PIL open -> RGB); renders (location tests) are drawn on the full-resolution image exactly as v8 (p26 location.render /
P27.render) and then passed through the same transform.

Run inside the Derm1M linear-probe environment (cwd = Derm1M/linear_probe, PYTHONPATH=../src, HF offline), e.g.
    python gfeat.py bcn | ham | pad_e7 | pad_p27 | bcnloc_inside | bcnloc_outside | padloc_inside | padloc_outside | verify
Output: /workspace/data/v11/G/<set>.npy (float32, rows in <set>_keys.csv order; key = image file name) + <set>.json."""
import hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image

D1M = Path("/workspace/third_party/Derm1M/linear_probe"); assert Path.cwd() == D1M, "run with cwd = Derm1M/linear_probe"
sys.path.insert(0, str(D1M))
from models import get_encoder                                                   # noqa: E402  (Derm1M)
from panderm_model.downstream.extract_features import extract_features_from_dataloader  # noqa: E402
from datasets.derm_data import Derm_Dataset                                       # noqa: E402

REPO = Path("/workspace/Where_shortcut_sits"); OUT = Path("/workspace/data/v11/G"); OUT.mkdir(parents=True, exist_ok=True)
MODEL = "open_clip_hf-hub:redlessone/DermLIP_ViT-B-16"
LPD = Path("/workspace/data/p1_dermfmzero/lp/linear_probe"); E7 = {"HAM": LPD / "HAM-official-7-lp/meta.csv", "PAD": LPD / "pad-lp/meta.csv"}
BCN = Path("/workspace/data/p26_panderm/bcn/BCN20000"); HAMI = Path("/workspace/data/p1_ham/HAM10000_clean/ISIC2018")
HAMC = Path("/workspace/data/p1_ham/HAM10000_clean/ISIC2018_splits/HAM_clean.csv"); P27W = Path("/workspace/data/p27_padufes")
FE8 = Path("/workspace/data/v8/feats"); FE = Path("/workspace/data/v7l_p1")


def _mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


class Arr(torch.utils.data.Dataset):
    """(transform(image), 0, key) from a loader returning an RGB uint8 array (renders) or a PIL path."""
    def __init__(self, keys, get, tf): self.keys, self.get, self.tf = list(keys), get, tf
    def __len__(self): return len(self.keys)
    def __getitem__(self, i):
        a = self.get(self.keys[i]); im = Image.open(a).convert("RGB") if isinstance(a, (str, Path)) else Image.fromarray(a)
        return self.tf(im), 0, self.keys[i]


def spec(name):
    """(keys, loader) for a set; key = image file name as used by the v8 feature tags."""
    if name == "bcn":
        k = list(pd.read_csv(BCN / "bcn20000.csv").image); return k, (lambda n: BCN / "images" / n)
    if name == "ham":
        k = list(pd.read_csv(HAMC).image); return k, (lambda n: HAMI / n)
    if name == "pad_e7":
        m = pd.read_csv(E7["PAD"]); p = dict(zip(m.image_path.str.split("/").str[-1], m.image_path)); return list(p), (lambda n: D1M.parent / p[n])
    if name == "pad_p27":
        k = list(pd.read_csv(P27W / "table.csv").img_id); IM = P27W / "img512"; return k, (lambda n: IM / (Path(n).stem + ".jpg"))
    if name.startswith("bcnloc_"):
        pos = name.split("_")[1]; LOC = _mod("p26_location", REPO / "scripts/replication/p26_panderm/location.py")
        k = list(pd.read_csv(FE8 / f"bcnloc_{pos}_new_names.csv").name); t = pd.read_csv(FE / "disc_table.csv").set_index("image")
        cx, cy = ("ix", "iy") if pos == "inside" else ("ox", "oy"); return k, (lambda n: LOC.render(n, (t.at[n, cx], t.at[n, cy])))
    if name.startswith("padloc_"):
        pos = name.split("_")[1]; P27 = _mod("p27_evaluate", REPO / "scripts/replication/p27_padufes/evaluate.py")
        k = list(pd.read_csv(FE8 / f"padloc_{pos}_names.csv").name); place = pd.read_pickle(P27W / "place.pkl")
        return k, (lambda n: P27.render(P27.load(n), place[n][pos]))
    raise ValueError(name)


def encoder():
    model, tf = get_encoder(MODEL); model = model.eval().cuda(); return model, tf


def extract(model, ds, bs=256, nw=5):
    args = type("A", (), {"model": MODEL})()
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=False)
    return extract_features_from_dataloader(args, model, dl)


def run(name):
    if (OUT / f"{name}.npy").exists(): print("exists", name, flush=True); return
    keys, get = spec(name); assert len(set(keys)) == len(keys), "duplicate keys"
    model, tf = encoder(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    r = extract(model, Arr(keys, get, tf)); E = r["embeddings"]
    assert [Path(f).name for f in r["filenames"]] == [Path(k).name for k in keys] and np.isfinite(E).all() and E.shape == (len(keys), 512)
    np.save(OUT / f"{name}.npy.tmp.npy", E.astype(np.float32)); os.replace(OUT / f"{name}.npy.tmp.npy", OUT / f"{name}.npy")
    pd.DataFrame({"key": keys}).to_csv(OUT / f"{name}_keys.csv", index=False)
    meta = {"set": name, "n": len(keys), "dim": int(E.shape[1]), "model": MODEL, "transform": repr(tf), "seconds": time.time() - t0,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
            "keys_sha1": hashlib.sha1("\n".join(keys).encode()).hexdigest()}
    json.dump(meta, open(OUT / f"{name}.json", "w"), indent=1); print("GFEAT_DONE", meta, flush=True)


def verify():
    """Our dataset path == Derm1M's own Derm_Dataset path on PAD and HAM training images (E7 csvs); HAM_clean vs E7 HAM bytes;
    E7 PAD PNG vs P27 JPG source (size, bytes)."""
    model, tf = encoder(); out = {}
    for ds in ("PAD", "HAM"):
        m = pd.read_csv(E7[ds]); m = m[m.split == "train"].head(64).reset_index(drop=True)
        ref = extract(model, _TrainDS(m, tf), bs=32, nw=2)["embeddings"]
        keys = list(m.image_path.str.split("/").str[-1]); p = dict(zip(keys, m.image_path))
        ours = extract(model, Arr(keys, lambda n: D1M.parent / p[n], tf), bs=32, nw=2)["embeddings"]
        out[f"{ds}_max_abs_diff_vs_Derm_Dataset"] = float(np.abs(ref - ours).max())
    m = pd.read_csv(E7["HAM"]); m["image"] = m.image_path.str.split("/").str[-1]
    same = [hashlib.md5(open(D1M.parent / a, "rb").read()).digest() == hashlib.md5(open(HAMI / b, "rb").read()).digest() for a, b in zip(m.image_path, m.image)]
    out["HAM_E7_vs_HAM_clean_byte_identical"] = f"{sum(same)}/{len(same)}"
    m = pd.read_csv(E7["PAD"]).head(50); IM = P27W / "img512"; sz = []
    for a in m.image_path:
        n = Path(a).name; sz.append((Image.open(D1M.parent / a).size, Image.open(IM / (Path(n).stem + ".jpg")).size))
    out["PAD_sizes_e7_vs_p27_first50"] = sorted({str(s) for s in sz})[:10]
    json.dump(out, open(OUT / "verify.json", "w"), indent=1); print("GFEAT_VERIFY", out, flush=True)


class _TrainDS(torch.utils.data.Dataset):
    """Derm_Dataset's own __getitem__ (root + image_path, PIL RGB, transform) without its train-split shuffling."""
    def __init__(self, df, tf): self.d = Derm_Dataset(df=df.assign(split="test"), root="../", image_key="image_path", test=True, transforms=tf)
    def __len__(self): return len(self.d)
    def __getitem__(self, i): return self.d[i]


if __name__ == "__main__":
    for a in sys.argv[1:]: verify() if a == "verify" else run(a)
