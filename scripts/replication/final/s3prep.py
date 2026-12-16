"""A73 Step 3 preparation (label-free inputs only; no model is fitted and nothing is scored here).
Datasets (results/final/datasets.md): HIBA, MSKCC, PATCH16 from PanDerm's benchmark archive, their CSV and split unchanged.
  table  /workspace/data/final/step3/<ds>/table.csv: image, file, y (binary_label for binary sets, label for PATCH16), split,
         cluster (patient_id for HIBA / MSKCC; slide number 'ws_<n>' parsed from the PATCH16 file name), metadata fields
  masks  lesion masks at 224 x 224 from the shared lesion U-Net (unet_resnet34_384.pt), P27's procedure exactly (evaluate.masks)
  dfz    DermFM-Zero, v17's extraction (8 dihedral views, blocks 6..21 + G) -> feat_dfz.npz
  L      v8's lesion block (v8feats.run: encoders pd, dl; views masked, ring; D4) -> /workspace/data/v8/feats/s3_<ds>_*.npy
  lp     PanDerm-L features with their LP encoder (armv3._encoder.forward_features, as P27.lp_feats), for probe + M (HIBA, MSKCC)
Metadata block M (vF, secondary): v19 encoding (categoricals one-hot incl. missing; numerics + missing flag) of the label-free
fields fixed in datasets.md.   python s3prep.py table|masks|dfz|L|lp <ds>"""
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; REP = HERE.parent
S3 = Path("/workspace/data/final/step3")
SRC = {"HIBA": ("HIBA/HIBA/hiba.csv", "HIBA/HIBA/images", True), "MSKCC": ("MSKCC/MSKCC/mskcc.csv", "MSKCC/MSKCC/images", True),
       "PATCH16": ("PATCH16/WSI_patch_data/patch.csv", "PATCH16/WSI_patch_data/images", False),
       "Dermnet": ("Dermnet/Dermnet/dermnet.csv", "Dermnet/Dermnet/images", False)}
META = {"HIBA": {"num": ["age_approx"], "cat": ["anatom_site_general", "sex", "family_hx_mm", "personal_hx_mm", "dermoscopic_type", "image_type"]},
        "MSKCC": {"num": ["age_approx", "clin_size_long_diam_mm"], "cat": ["anatom_site_general", "sex", "family_hx_mm", "personal_hx_mm", "dermoscopic_type", "image_type"]}}


def table(ds):
    c, im, binary = SRC[ds]; d = pd.read_csv(S3 / c, low_memory=False); out = S3 / ds; out.mkdir(parents=True, exist_ok=True)
    nm = d.image.astype(str); key = nm if nm.is_unique else pd.Series([f"r{i:05d}__{n}" for i, n in enumerate(nm)])   # Dermnet: duplicated file names -> row keys
    t = pd.DataFrame({"image": key.to_numpy(), "file": [str(S3 / im / n) for n in nm],
                      "y": (d.binary_label if binary else d.label).astype(int).to_numpy(), "split": d.split.to_numpy()})
    if binary: t["cluster"] = d.patient_id.astype(str).where(d.patient_id.notna(), "img_" + nm).to_numpy()
    elif ds == "PATCH16": t["cluster"] = [("ws_" + m.group(1)) if (m := re.search(r"_ws_(\d+)_", n)) else "img_" + n for n in nm]
    else: t["cluster"] = t.image                                                                                         # Dermnet: image level (no ids)
    for k in META.get(ds, {}).get("num", []) + META.get(ds, {}).get("cat", []): t["meta_" + k] = d[k]
    assert t.image.is_unique and all(os.path.exists(f) for f in t.file), "missing files"
    t.to_csv(out / "table.csv", index=False)
    print("TABLE", ds, len(t), t.split.value_counts().to_dict(), "classes", t.y.nunique(), "clusters", t.cluster.nunique(), flush=True)


def load_table(ds): return pd.read_csv(S3 / ds / "table.csv", low_memory=False)


def metadata(ds, t):
    parts = []
    for k in META[ds]["num"]:
        v = pd.to_numeric(t["meta_" + k], errors="coerce"); parts.append(pd.DataFrame({k: v.fillna(0.0), k + "_na": v.isna().astype(float)}))
    for k in META[ds]["cat"]:
        parts.append(pd.get_dummies(t["meta_" + k].astype(str).where(t["meta_" + k].notna(), "NA").str.upper(), prefix=k).astype(float))
    return pd.concat(parts, axis=1).to_numpy(np.float64)


def masks(ds):
    import cv2, torch.nn.functional as F, segmentation_models_pytorch as smp
    t = load_table(ds); net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda(); M = []; fb = 0
    class D(torch.utils.data.Dataset):
        def __len__(self): return len(t)
        def __getitem__(self, i): return torch.from_numpy(np.asarray(Image.open(t.file[i]).convert("RGB").resize((224, 224), Image.BILINEAR)).copy())
    with torch.no_grad():
        for x in torch.utils.data.DataLoader(D(), batch_size=32, num_workers=5):
            x = (F.interpolate(x.cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for m in (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                if not m.sum(): fb += 1
                M.append(m if m.sum() else np.ones_like(m))
    M = np.stack(M); np.save(S3 / ds / "masks224.npy", M)
    print("MASKS", ds, M.shape, "empty->full fallbacks", fb, "mean area", round(float(M.mean()), 3), flush=True)


def dfz(ds):
    sys.path.insert(0, str(REP / "v17")); import v17feat as F17
    t = load_table(ds); m, tf = F17.R.model(); cap = {}
    hooks = [m.visual.trunk.blocks[l - 1].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, o[:, 1:, :].mean(1))) for l in F17.LAYERS]
    F = np.zeros((len(t), 8, len(F17.LAYERS) + 1, 1024), np.float16)
    dl = torch.utils.data.DataLoader(F17.DS(list(t.file), tf), batch_size=16, num_workers=5, pin_memory=True)
    with torch.inference_mode():
        for b, (x, ix) in enumerate(dl):
            v = F17.views(x.cuda(non_blocking=True)); bs = v.shape[0]; g, _ = m.visual(v.flatten(0, 1))
            out = torch.stack([cap[l] for l in F17.LAYERS] + [g], 1).float().view(bs, 8, len(F17.LAYERS) + 1, 1024)
            assert torch.isfinite(out).all(); F[ix.numpy()] = out.cpu().numpy().astype(np.float16)
            if b % 200 == 0: print(ds, b * 16, "/", len(t), flush=True)
    for h in hooks: h.remove()
    np.savez(S3 / ds / "feat_dfz.npz", keys=t.image.to_numpy(), F=F); print("DFZ_DONE", ds, F.shape, flush=True)


def L(ds):
    sys.path[:0] = [str(REP / "v8"), str(REP / "v7l_p1")]; import v8feats as VF
    t = load_table(ds); Mk = np.load(S3 / ds / "masks224.npy"); fmap = dict(zip(t.image, t.file)); Md = {n: Mk[i] for i, n in enumerate(t.image)}
    tag = f"s3_{ds}"; pd.DataFrame({"name": t.image}).to_csv(VF.OUT / f"{tag}_names.csv", index=False)
    load = lambda n: np.asarray(Image.open(fmap[n]).convert("RGB"))
    for enc in ("dl", "pd"): VF.run(None, enc, ["masked", "ring"], names=list(t.image), loader=load, M=Md, tag=tag)
    print("L_DONE", ds, flush=True)


def lp(ds):
    sys.path[:0] = [str(REP / "arm_v3"), str(REP / "v7l_p1")]; import armv3
    t = load_table(ds); m, tf = armv3._encoder(); out = []
    class D(torch.utils.data.Dataset):
        def __len__(self): return len(t)
        def __getitem__(self, i): return tf(Image.open(t.file[i]).convert("RGB"))
    with torch.inference_mode():
        for x in torch.utils.data.DataLoader(D(), batch_size=64, num_workers=5):
            out.append(m.forward_features(x.cuda(), is_train=False).float().cpu().numpy())
    X = np.concatenate(out); np.savez(S3 / ds / "feat_lp.npz", keys=t.image.to_numpy(), X=X); print("LP_DONE", ds, X.shape, flush=True)


if __name__ == "__main__":
    {"table": table, "masks": masks, "dfz": dfz, "L": L, "lp": lp}[sys.argv[1]](sys.argv[2])
