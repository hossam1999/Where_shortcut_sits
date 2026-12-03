"""P13 (A63-P13): HAM10000 data, the registered splits and 224-px caches for the BIIGMA-Net re-implementation.

Splits (registration, `docs/PREREGISTRATION_REPLICATION.md` A63-P13):
  test        = 20 % of the 10,015 images, stratified by `dx`, image level, seed 0   (paper: "80:20 train-test")
  training    = the other 80 % (8,012)
  calibration = 15 % of training, stratified, seed 0                                   (A68 calibration set)
  train'      = the rest of training (6,810)
  inner val   = 10 % of train' (calibration stage) or of training (final runs), stratified, seed 0
Images: resized to 224 x 224 with nearest-neighbour interpolation (the code base's Keras `flow_from_directory` default), kept
as uint8; the model divides by 255 (paper Sec. 3.1). Lesion masks (HAM10000 manual, Tschandl) resized the same way.

    python scripts/replication/p13_biigma/data.py build     # unzip, cache, write splits + summary
"""
import json, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RAW = Path("/workspace/data/ham10000")
W = Path("/workspace/data/p13")
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results/replication/biigma"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]   # alphabetical, as Keras flow_from_directory orders folders
SIZE = 224
FILES = {"metadata": "file_4338392", "masks": "file_3838943", "part1": "file_3172585", "part2": "file_3172584"}


def metadata() -> pd.DataFrame:
    md = pd.read_csv(RAW / FILES["metadata"])
    md["y"] = md["dx"].map({c: i for i, c in enumerate(CLASSES)})
    assert md["y"].notna().all() and len(md) == 10015, len(md)
    return md.sort_values("image_id").reset_index(drop=True)


def splits(md: pd.DataFrame) -> dict:
    ids, y = md["image_id"].to_numpy(), md["y"].to_numpy()
    tr, te = train_test_split(ids, test_size=0.20, stratify=y, random_state=0)
    ytr = md.set_index("image_id").loc[tr, "y"].to_numpy()
    trp, cal = train_test_split(tr, test_size=0.15, stratify=ytr, random_state=0)
    ytrp = md.set_index("image_id").loc[trp, "y"].to_numpy()
    trp_fit, trp_val = train_test_split(trp, test_size=0.10, stratify=ytrp, random_state=0)
    tr_fit, tr_val = train_test_split(tr, test_size=0.10, stratify=ytr, random_state=0)
    out = {"test": te, "train": tr, "calib": cal, "trainp": trp, "trainp_fit": trp_fit, "trainp_val": trp_val,
           "train_fit": tr_fit, "train_val": tr_val}
    return {k: sorted(map(str, v)) for k, v in out.items()}


def _unzip(name: str, dest: Path):
    with zipfile.ZipFile(RAW / FILES[name]) as z:
        for m in z.namelist():
            if m.lower().endswith((".jpg", ".png")):
                out = dest / Path(m).name
                if not out.exists():
                    out.write_bytes(z.read(m))


def build():
    W.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    img_dir, msk_dir = W / "images", W / "masks"
    img_dir.mkdir(exist_ok=True); msk_dir.mkdir(exist_ok=True)
    for p in ("part1", "part2"):
        _unzip(p, img_dir)
    _unzip("masks", msk_dir)
    md = metadata()
    n = len(md)
    X = np.zeros((n, SIZE, SIZE, 3), np.uint8)
    M = np.zeros((n, SIZE, SIZE), np.uint8)
    for i, iid in enumerate(md["image_id"]):
        X[i] = np.asarray(Image.open(img_dir / f"{iid}.jpg").convert("RGB").resize((SIZE, SIZE), Image.NEAREST))
        m = Image.open(msk_dir / f"{iid}_segmentation.png").convert("L").resize((SIZE, SIZE), Image.NEAREST)
        M[i] = (np.asarray(m) > 127).astype(np.uint8)
    np.save(W / "images224.npy", X); np.save(W / "masks224.npy", M)
    md[["image_id", "lesion_id", "dx", "y"]].to_csv(W / "index.csv", index=False)
    sp = splits(md)
    json.dump(sp, open(W / "splits.json", "w"))
    # committed: split membership (ids only, no images) + a summary
    rows = [{"image_id": i, "split": k} for k in ("test", "calib", "trainp") for i in sp[k]]
    pd.DataFrame(rows).to_csv(RES / "splits.csv", index=False)
    y = md.set_index("image_id")["y"]
    summ = {k: {"n": len(v), "per_class": {CLASSES[c]: int((y.loc[v] == c).sum()) for c in range(7)}} for k, v in sp.items()}
    summ["mask_fraction_mean"] = float(M.mean())
    summ["empty_masks"] = int((M.reshape(n, -1).sum(1) == 0).sum())
    json.dump(summ, open(RES / "data_summary.json", "w"), indent=1)
    print(json.dumps({k: v["n"] if isinstance(v, dict) and "n" in v else v for k, v in summ.items()}, indent=1))


def load(split_names=("train",)):
    """-> images uint8 (N,224,224,3), labels, ids for each requested split, from the cache."""
    X = np.load(W / "images224.npy", mmap_mode="r")
    idx = pd.read_csv(W / "index.csv")
    pos = {iid: i for i, iid in enumerate(idx["image_id"])}
    sp = json.load(open(W / "splits.json"))
    out = {}
    for s in split_names:
        ii = np.array([pos[i] for i in sp[s]])
        out[s] = (np.ascontiguousarray(X[ii]), idx["y"].to_numpy()[ii], np.array(sp[s]))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
