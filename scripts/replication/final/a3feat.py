"""A73 Amendment 3 features (label-free), same procedures as Step 3 (s3prep.py):
  dfz    DermFM-Zero, v17's extraction (8 dihedral views, blocks 6..21 + G)       -> /workspace/data/final/a3/dfz_<set>.npz
  masks  shared lesion U-Net, P27 / Step 3 procedure (224 masks)                    -> /workspace/data/final/a3/masks_<set>.npy
  L      v8 lesion block (dl then pd encoders; masked + ring views, D4)             -> v8 feats tag a3_<set>
Sets: bcn (PanDerm's BCN20000 release; dfz only, its L exists as v8 tag 'bcn'), cbdebug (the 2,594 ISIC 2018 Task 1/2 images of the
Bissoto trap sets used by P16; key = ISIC id + '.png' as P16), epvt (the 20,599 ISIC 2019 images of Bissoto's trap sets bias 1 / 0.9,
split 1; key = ISIC id).  Native image files throughout.
    cd /workspace/third_party/DermFM-Zero && PYTHONPATH=src:linear_probe python a3feat.py dfz <set>
    python a3feat.py masks|L <set>"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
OUT = Path("/workspace/data/final/a3"); OUT.mkdir(parents=True, exist_ok=True)
REP = Path("/workspace/Where_shortcut_sits/scripts/replication")
TS = Path("/workspace/third_party/bissoto_ag/trap_sets"); I19 = Path("/workspace/data/isic2019/ISIC_2019_Training_Input")


def sources(name):
    if name == "bcn":
        sys.path.insert(0, str(REP / "v7l_p1")); import common as C
        df = C.load_df(); return list(df.image), [str(C.IMG / n) for n in df.image]
    if name == "cbdebug":
        ids = sorted(set().union(*[set(pd.read_csv(f"/workspace/data/p16_cbdebug/split{k}_{s}.csv")["image"].astype(str)) for k in range(1, 6) for s in ("train", "val", "test")]))
        root = Path("/workspace/data/isic2018/ISIC2018_Task1-2_Training_Input")
        return [Path(i).stem + ".png" for i in ids], [str(root / (Path(i).stem + ".jpg")) for i in ids]
    if name == "epvt":
        ids = sorted(set().union(*[set(pd.read_csv(TS / f"{s}_bias_{b}_1.csv").image.astype(str).str.extract(r"(ISIC_\d+)")[0]) for b in ("1", "0.9") for s in ("train", "val", "test")]))
        f = lambda i: I19 / f"{i}.jpg" if (I19 / f"{i}.jpg").exists() else I19 / f"{i}_downsampled.jpg"
        return ids, [str(f(i)) for i in ids]
    raise KeyError(name)


def loaders(name):
    """(keys, loader key -> uint8 RGB array) for every set, including the location renders:
    bcnloc_<pos>: BCN20000 images feasible for both disc positions (E2: disc_table.csv), disc drawn by P26 location.render;
    cbd224: P16's 224 images (images224.npz; the location test's clean images); cbdloc_<pos>: P16's disc renders (location/disc_images.npz)."""
    if name.startswith("bcnloc_"):
        sys.path[:0] = [str(REP / "v7l_p1"), str(REP / "p26_panderm")]; import common as C, location as LOC
        t = pd.read_csv(C.FE / "disc_table.csv"); f = t[t.feasible]; c = ("ox", "oy") if name.endswith("outside") else ("ix", "iy")
        place = {n: (x, y) for n, x, y in zip(f.image, f[c[0]], f[c[1]])}; return list(f.image), (lambda n: LOC.render(n, place[n]))
    if name == "cbd224":
        z = np.load("/workspace/data/p16_cbdebug/images224.npz"); X = z["X"]; pos = {k: i for i, k in enumerate(z["ids"])}
        return list(z["ids"]), (lambda n: X[pos[n]])
    if name.startswith("cbdloc_"):
        z = np.load("/workspace/data/p16_cbdebug/location/disc_images.npz"); X = z[name.split("_")[1]]; pos = {k: i for i, k in enumerate(z["ids"])}
        return list(z["ids"]), (lambda n: X[pos[n]])
    if name == "hamloc_clean":   # A73 am. 16: no-disc rows through the disc rows' path (lossless PNG of the same decoded image, hamloc masks224)
        H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); keys = list(t.image[(~t.pres) | (t.split == "test")])
        return keys, (lambda n: np.asarray(Image.open(H / "clean_png" / f"{Path(n).stem}.png").convert("RGB")))
    if name.startswith("hamloc_"):
        H = Path("/workspace/data/final/hamloc"); t = pd.read_csv(H / "table.csv"); keys = list(t.image[t.pres]); v = name.split("_")[1]
        return keys, (lambda n: np.asarray(Image.open(H / v / f"{Path(n).stem}.png").convert("RGB")))
    keys, files = sources(name); fm = dict(zip(keys, files)); return keys, (lambda n: np.asarray(Image.open(fm[n]).convert("RGB")))


def masks_for(name, keys):
    """224 lesion masks: P16's masks224 for the cbd sets (as P16 v7L), E2's masks224.npz for bcnloc, else masks_<set>.npy."""
    if name == "cbd224" or name.startswith("cbdloc_"):
        ids = list(np.load("/workspace/data/p16_cbdebug/images224.npz")["ids"]); M = np.load("/workspace/data/p16_cbdebug/masks224.npy"); pos = {k: i for i, k in enumerate(ids)}
        return {n: M[pos[n]] for n in keys}
    if name.startswith("bcnloc_"):
        sys.path.insert(0, str(REP / "v7l_p1")); import common as C; M = dict(np.load(C.W / "masks224.npz")); return {n: M[n] for n in keys}
    if name.startswith("hamloc_"):
        M = dict(np.load("/workspace/data/final/hamloc/masks224.npz")); return {n: M[n] for n in keys}
    Mk = np.load(OUT / f"masks_{name}.npy"); return {n: Mk[i] for i, n in enumerate(keys)}


class LDS(torch.utils.data.Dataset):
    def __init__(self, keys, load, tf): self.k, self.load, self.tf = keys, load, tf
    def __len__(self): return len(self.k)
    def __getitem__(self, i): return self.tf(Image.fromarray(np.ascontiguousarray(self.load(self.k[i])))), i


def dfz(name):
    sys.path.insert(0, str(REP / "v17")); import v17feat as F17
    keys, load = loaders(name)
    m, tf = F17.R.model(); cap = {}
    hooks = [m.visual.trunk.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].mean(1))) for l in F17.LAYERS]
    F = np.zeros((len(keys), 8, len(F17.LAYERS) + 1, 1024), np.float16)
    dl = torch.utils.data.DataLoader(LDS(keys, load, tf), batch_size=16, num_workers=4, pin_memory=True)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            v = F17.views(x.cuda(non_blocking=True)); bs = v.shape[0]; g, _ = m.visual(v.flatten(0, 1))
            out = torch.stack([cap[l] for l in F17.LAYERS] + [g], 1).float().view(bs, 8, len(F17.LAYERS) + 1, 1024)
            assert torch.isfinite(out).all(); F[ix.numpy()] = out.cpu().numpy().astype(np.float16)
            if b % 200 == 0: print(name, b * 16, "/", len(keys), flush=True)
    for h in hooks: h.remove()
    np.savez(OUT / f"dfz_{name}.npz", keys=np.array(keys), F=F); print("A3FEAT_DONE dfz", name, F.shape, flush=True)


def masks(name):
    import cv2, torch.nn.functional as F, segmentation_models_pytorch as smp
    keys, files = sources(name); net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda(); M = []; fb = 0
    class D(torch.utils.data.Dataset):
        def __len__(self): return len(files)
        def __getitem__(self, i): return torch.from_numpy(np.asarray(Image.open(files[i]).convert("RGB").resize((224, 224), Image.BILINEAR)).copy())
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(D(), batch_size=32, num_workers=4):
            x = (F.interpolate(x.cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for m in (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                if not m.sum(): m = np.ones_like(m); fb += 1
                M.append(m)
    np.save(OUT / f"masks_{name}.npy", np.stack(M)); print("A3FEAT_DONE masks", name, len(M), "fallback", fb, flush=True)


def L(name):
    sys.path[:0] = [str(REP / "v8"), str(REP / "v7l_p1")]; import v8feats as VF
    keys, load = loaders(name); Md = masks_for(name, keys)
    tag = f"a3_{name}"; pd.DataFrame({"name": keys}).to_csv(VF.OUT / f"{tag}_names.csv", index=False)
    for enc in os.environ.get("A3_ENCS", "pd").split(","): VF.run(None, enc, ["masked", "ring"], names=list(keys), loader=load, M=Md, tag=tag)   # A73 am. 5: PanDerm-L only
    print("A3FEAT_DONE L", name, flush=True)


if __name__ == "__main__":
    {"dfz": dfz, "masks": masks, "L": L}[sys.argv[1]](sys.argv[2])
