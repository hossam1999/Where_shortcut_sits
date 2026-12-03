"""P9c (A63-P9c): PneumoniaMNIST shortcut benchmark, rendered exactly as SilverLining's released
`dataloaders/pnu_dataset.py` (@785feb6), plus the A68/A69 calibration split (seed 0, stratified, 15 %).

Rendering = their `PnuDataset.get_bias_labels` + `apply_bias` + ToTensor/ImageNet-Normalize (unit-tested pixel for pixel against
their loader in tests/test_p9c_silverlining.py). Everything is kept as uint8 RGB tensors; normalisation happens on the GPU.
"""
import os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PNU_NPZ = os.environ.get("P9C_PNU_NPZ", "/workspace/data/pnu/pneumoniamnist_224.npz")
PNU_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

R1 = 0.95  # pnu_dataset.get_dataloaders: r1


def splitups(setting):
    """(train, valid/test) bias_perc dicts of pnu_dataset.get_dataloaders for a setting."""
    r1, r2 = R1, 1 - R1
    code = {"pnu_spatial": 1, "pnu_spectral": 2, "pnu_both": 3}[setting]
    def mk(frac):
        d = {"spatial": (0.0, 1), "spectral": (0.0, 2), "both": (0.0, 3), "none": (1 - frac, 0)}
        key = {1: "spatial", 2: "spectral", 3: "both"}[code]
        d[key] = (frac, code)
        return d
    tr = mk(r1); tr["none"] = (r2, 0)
    return tr, mk(0.50)


def get_bias_labels(y_r, bias_perc):
    """Verbatim logic of PnuDataset.get_bias_labels (per-class first-n assignment, then a seed-42 permutation of the split)."""
    y_b = np.zeros_like(y_r)
    for i in np.unique(y_r):
        idx = np.where(y_r == i)[0]
        num_spatial = int(len(idx) * bias_perc["spatial"][0])
        num_spectral = int(len(idx) * bias_perc["spectral"][0])
        num_both = int(len(idx) * bias_perc["both"][0])
        idx_spatial = idx[:num_spatial]
        idx_spectral = idx[num_spatial:num_spatial + num_spectral]
        idx_both = idx[num_spatial + num_spectral:num_spatial + num_spectral + num_both]
        idx_none = idx[num_spatial + num_spectral + num_both:]
        y_b[idx_none] = bias_perc["none"][1]
        y_b[idx_spatial] = bias_perc["spatial"][1]
        y_b[idx_spectral] = bias_perc["spectral"][1]
        y_b[idx_both] = bias_perc["both"][1]
    st = np.random.get_state()
    np.random.seed(42)
    y_b = np.random.permutation(y_b)
    np.random.set_state(st)
    return y_b


_FONT = {}


def apply_bias(img, label, bias_label, counter_bias):
    """Verbatim logic of PnuDataset.apply_bias (PIL in, PIL out)."""
    img = img.convert("RGB")
    if counter_bias:
        label = {0: 1, 1: 0}[label]

    def spatial(image):
        draw = ImageDraw.Draw(image)
        width, height = image.size
        font_size = min(width, height) // 10
        if font_size not in _FONT:
            _FONT[font_size] = ImageFont.truetype("DejaVuSans.ttf", font_size)
        font = _FONT[font_size]
        padding = width // 10
        if label == 0:
            draw.text((padding, padding), "R", fill=(255, 255, 255), font=font)
        else:
            text_width = draw.textlength("L", font=font)
            draw.text((width - padding - text_width, padding), "L", fill=(255, 255, 255), font=font)
        return image

    def spectral(image):
        a = np.array(image)
        a = a * 1.1 if label == 0 else a * 0.9
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    if bias_label == 1:
        img = spatial(img)
    elif bias_label == 2:
        img = spectral(img)
    elif bias_label == 3:
        img = spectral(spatial(img))
    return img


def load_npz():
    d = np.load(PNU_NPZ)
    return {"train": (d["train_images"], d["train_labels"].ravel().astype(np.int64)),
            "valid": (d["val_images"], d["val_labels"].ravel().astype(np.int64)),
            "test": (d["test_images"], d["test_labels"].ravel().astype(np.int64))}


def calibration_split(y_train, seed=0, frac=0.15):
    """A63-P9c: stratified (by class) 15 % calibration pool from the training split, seed 0. Returns (train_prime_idx, pool_idx)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y_train))
    tr, pool = train_test_split(idx, test_size=frac, stratify=y_train, random_state=seed)
    return np.sort(tr), np.sort(pool)


def render(images, labels, bias_perc, counter_bias):
    """Render a split (their protocol). Returns dict of uint8 RGB tensor (n,3,H,W), label, bias_label, img_idx."""
    y_b = get_bias_labels(labels, bias_perc)
    out = np.empty((len(images), 3, images.shape[1], images.shape[2]), dtype=np.uint8)
    for i in range(len(images)):
        im = apply_bias(Image.fromarray(images[i]).convert("RGB"), int(labels[i]), int(y_b[i]), counter_bias)
        out[i] = np.asarray(im).transpose(2, 0, 1)
    return {"img": torch.from_numpy(out), "label": torch.from_numpy(labels.astype(np.int64)),
            "bias_label": torch.from_numpy(y_b.astype(np.int64))}


def build(setting, mode):
    """Rendered splits for a setting.
    mode 'calib': train = train' (rendered with the training protocol), valid = released validation split, eval = calibration pool
                  rendered with the counter-test protocol. The test split is NEVER loaded in this mode.
    mode 'final': train = the full 4,708 training images, valid = released validation, eval = test_counter (624).
    img_idx = index into the ORIGINAL npz split (training index for train'/pool, test index for test_counter)."""
    assert mode in ("calib", "final")
    d = np.load(PNU_NPZ)
    tr_bp, te_bp = splitups(setting)
    Xtr, ytr = d["train_images"], d["train_labels"].ravel().astype(np.int64)
    Xva, yva = d["val_images"], d["val_labels"].ravel().astype(np.int64)
    if mode == "calib":
        tp, pool = calibration_split(ytr)
        train = render(Xtr[tp], ytr[tp], tr_bp, False); train["img_idx"] = torch.from_numpy(tp)
        ev = render(Xtr[pool], ytr[pool], te_bp, True); ev["img_idx"] = torch.from_numpy(pool)
        ev["split"] = "calib_counter"
    else:
        Xte, yte = d["test_images"], d["test_labels"].ravel().astype(np.int64)
        train = render(Xtr, ytr, tr_bp, False); train["img_idx"] = torch.arange(len(ytr))
        ev = render(Xte, yte, te_bp, True); ev["img_idx"] = torch.arange(len(yte))
        ev["split"] = "test_counter"
    va = render(Xva, yva, te_bp, False); va["img_idx"] = torch.arange(len(yva))
    return {"train": train, "valid": va, "eval": ev}


def normalize(u8, device):
    """uint8 RGB -> ToTensor + ImageNet Normalize (their tfms)."""
    x = u8.to(device, non_blocking=True).float().div_(255.0)
    return (x - MEAN.to(device)) / STD.to(device)
