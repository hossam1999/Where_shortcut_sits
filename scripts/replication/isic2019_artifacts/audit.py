"""Audit of natural in-ROI artifacts in ISIC 2019 (author's request, 2026-12-05). Masks: Wegley et al. 2026, 'Dermatology Skin
Lesion Image Analysis', Missouri S&T Scholars' Mine (doi 10.71674/man1-qa33, CC BY-NC): <ISIC id>_inkmark / _hairmask (hair +
rulers) / _mvig .tiff, 255 = artifact. Images: our existing 224 x 224 ISIC 2019 arrays (p15 x224.npy + p17 x224_extra.npy, their
loader's Resize((224,224))); artifact masks resized the same way (nearest). Lesion ROI: shared lesion U-Net (HAM10000 masks).
Per image: artifact area, overlap with the lesion (fraction of the artifact inside the lesion, fraction of the lesion covered),
'in_roi' = artifact pixels inside the (dilated 5 px) lesion >= 1 % of the lesion area. Then label correlation (ISIC 2019 GT, 8 classes;
melanoma vs rest; malignant vs benign).
    python scripts/replication/isic2019_artifacts/audit.py <zip or folder> [...]"""
import io, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
OUT = Path("/workspace/data/shared/isic2019_artifact_masks"); RES = Path(__file__).resolve().parents[3] / "results/replication/isic2019_artifacts"
D = Path("/workspace/data/p17_patterncav")


def iter_masks(src):
    src = Path(src)
    if src.suffix == ".zip":
        z = zipfile.ZipFile(src)
        for n in z.namelist():
            if n.lower().endswith((".tif", ".tiff", ".png")):
                yield Path(n).name, lambda n=n: Image.open(io.BytesIO(z.read(n)))
    else:
        for p in src.rglob("*"):
            if p.suffix.lower() in (".tif", ".tiff", ".png"):
                yield p.name, lambda p=p: Image.open(p)


def main(srcs):
    import cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
    src = pd.read_csv(D / "x224_source.csv"); arrays = {"p15": np.load("/workspace/data/p15_apdg/isic/x224.npy", mmap_mode="r"),
                                                         "extra": np.load(D / "x224_extra.npy", mmap_mode="r")}
    row = {i: (s, r) for i, s, r in zip(src.image, src.src, src.row)}
    gt = pd.read_csv(D / "isic2019/ISIC_2019_Training_GroundTruth.csv").set_index("image")
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

    def lesion(img):
        with torch.no_grad():
            x = (F.interpolate(torch.from_numpy(img).cuda().permute(2, 0, 1)[None].float() / 255, size=384, mode="bilinear") - mean) / std
            p = (torch.sigmoid(net(x)) + torch.sigmoid(net(x.flip(3))).flip(3)) / 2
            m = (F.interpolate(p, size=224, mode="bilinear")[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        return m.astype(bool)

    rows, cache = [], {}
    for s in srcs:
        for name, opener in iter_masks(s):
            m = re.match(r"(ISIC_\d+)(?:_downsample(?:d)?)?_([a-z]+)\.", name)
            if not m or m.group(1) not in row: continue
            iid, kind = m.group(1), m.group(2)
            a = np.asarray(opener().convert("L").resize((224, 224), Image.NEAREST)) > 127
            if not a.any(): continue
            sname, r = row[iid]
            if iid not in cache: cache[iid] = lesion(np.array(arrays[sname][r]))
            les = cache[iid]
            les_d = cv2.dilate(les.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
            inside = (a & les_d).sum()
            rows.append({"image": iid, "kind": kind, "art_area": float(a.mean()), "lesion_area": float(les.mean()),
                         "frac_art_in_lesion": float(inside / a.sum()), "frac_lesion_covered": float((a & les).sum() / max(les.sum(), 1)),
                         "in_roi": bool(inside >= 0.01 * max(les.sum(), 1))})
    R = pd.DataFrame(rows).sort_values("art_area").drop_duplicates(["image", "kind"], keep="last")  # full-size and downsample copies: keep one
    RES.mkdir(parents=True, exist_ok=True); R.to_csv(RES / "artifact_overlap.csv", index=False)
    lab = gt.drop(columns=[c for c in gt.columns if c == "UNK"], errors="ignore").idxmax(1)
    allimg = pd.DataFrame({"image": gt.index, "dx": lab.values}); allimg["mel"] = allimg.dx == "MEL"
    allimg["malignant"] = allimg.dx.isin(["MEL", "BCC", "SCC", "AK"])
    for kind, g in R.groupby("kind"):
        for flag in ("any", "in_roi"):
            ids = set(g.image) if flag == "any" else set(g[g.in_roi].image)
            allimg[f"{kind}_{flag}"] = allimg.image.isin(ids)
    S = {}
    for c in [c for c in allimg.columns if c.endswith(("_any", "_in_roi"))]:
        S[c] = {"n": int(allimg[c].sum()), "rate_MEL": float(allimg[allimg.mel][c].mean()), "rate_nonMEL": float(allimg[~allimg.mel][c].mean()),
                "rate_malignant": float(allimg[allimg.malignant][c].mean()), "rate_benign": float(allimg[~allimg.malignant][c].mean()),
                "by_dx": allimg.groupby("dx")[c].mean().round(3).to_dict()}
    pd.DataFrame(S).T.to_csv(RES / "artifact_label_correlation.csv"); allimg.to_csv(RES / "isic2019_artifact_flags.csv", index=False)
    print(pd.DataFrame(S).T[["n", "rate_MEL", "rate_nonMEL", "rate_malignant", "rate_benign"]].round(3).to_string())
    print(R.groupby("kind")[["art_area", "frac_art_in_lesion", "frac_lesion_covered", "in_roi"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
