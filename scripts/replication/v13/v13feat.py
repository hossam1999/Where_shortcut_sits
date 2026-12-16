"""v13 inputs (docs/PREREGISTRATION_V13.md).  Normal venv (v8 imports), not the DermFM-Zero fork:
    python v13feat.py masks_pad     U-Net masks on the E7 PAD pixels (the P27 procedure, line for line, E7 loader)
    python v13feat.py l_pad         v8 frozen V2|pd+dl local block on the E7 PAD pixels (v8feats.run, tag pad_e7)
    python v13feat.py hashes        input / mask hashes for the HAM and PAD rows used by v13
Images, masks and features stay in /workspace/data (never committed)."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "v8"), str(HERE.parent / "v7l_p1")]
E7 = Path("/workspace/data/p1_dermfmzero/lp")            # meta image_path = 'data/linear_probe/...'
W = Path("/workspace/data/v13"); W.mkdir(parents=True, exist_ok=True)
UNET = "/workspace/data/shared/lesion_unet/unet_resnet34_384.pt"


def e7_meta(ds):
    d = pd.read_csv(E7 / f"linear_probe/{ds}/meta.csv"); d["key"] = d.image_path.map(lambda p: Path(p).name)
    d["file"] = d.image_path.map(lambda p: str(E7 / p.replace("data/", "", 1))); assert d.key.is_unique; return d


def pad_load(key): return np.asarray(Image.open(E7 / "linear_probe/pad-lp/images" / key).convert("RGB"))


def masks_pad():
    """evaluate.masks (p27_padufes) with the E7 loader: 224 input, U-Net at 384 + horizontal flip, > 0.5, largest component,
    empty -> all ones (flagged as fallback)."""
    import cv2, torch.nn.functional as F, segmentation_models_pytorch as smp
    d = e7_meta("pad-lp"); net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load(UNET, map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    M, fb = [], []
    with torch.no_grad():
        for i in range(0, len(d), 32):
            x = np.stack([np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR)) for f in d.file[i:i + 32]])
            x = (F.interpolate(torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            for m in (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8):
                k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                fb.append(int(m.sum() == 0)); M.append(m if m.sum() else np.ones_like(m))
    M = np.stack(M); np.save(W / "pad_e7_masks224.npy", M)
    pd.DataFrame({"key": d.key, "fallback": fb, "area": M.reshape(len(M), -1).mean(1)}).to_csv(W / "pad_e7_masks224.csv", index=False)
    print("MASKS_PAD_DONE", len(M), "fallback", sum(fb), "mean area", round(float(M.mean()), 3), flush=True)


def l_pad():
    import v8feats as VF
    d = e7_meta("pad-lp"); M = np.load(W / "pad_e7_masks224.npy"); Mp = {k: M[i] for i, k in enumerate(d.key)}
    pd.DataFrame({"name": d.key}).to_csv(VF.OUT / "pad_e7_names.csv", index=False)
    for e in ("pd", "dl"): VF.run(None, e, ["masked", "ring"], names=list(d.key), loader=pad_load, M=Mp, tag="pad_e7")
    print("L_PAD_DONE", flush=True)


def _sha(b): return hashlib.sha256(b).hexdigest()


def hashes():
    import e6
    out = {}
    d = e7_meta("pad-lp"); M = np.load(W / "pad_e7_masks224.npy")
    out["pad"] = {"n": len(d), "inputs_sha256": _sha("".join(_sha(open(f, "rb").read()) for f in d.file).encode()),
                  "masks_sha256": _sha(M.tobytes())}
    h = e7_meta("HAM-official-7-lp"); df = pd.read_csv(e6.CSV); assert set(h.key) == set(df.image)
    out["ham"] = {"n": len(h), "inputs_sha256": _sha("".join(_sha(open(f, "rb").read()) for f in sorted(h.file)).encode()),
                  "masks_sha256": _sha("".join(_sha(open(e6.SEG / f"{Path(k).stem}_segmentation.png", "rb").read()) for k in sorted(h.key)).encode())}
    json.dump(out, open(W / "input_hashes.json", "w"), indent=1); print("HASHES", out, flush=True)


if __name__ == "__main__":
    {"masks_pad": masks_pad, "l_pad": l_pad, "hashes": hashes}[sys.argv[1]]()
