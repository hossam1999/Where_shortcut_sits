"""Pewton et al. (CMPB 2024) DCA split-balanced dataset, rebuilt from the released split CSVs
(github.com/mmu-dermatology-research/dca_artifact_removal, Data/dataset_csv_files). ISIC images: shared ISIC cache when present,
else the ISIC API v2 full image (fetched once, not kept); Fitzpatrick17k melanoma images: the dataset CSV's source URLs.
Each image -> their res_crop (keep ratio, short side 224, centre crop 224; create_balanced_dca_dataset.py) -> JPEG q95 at
/workspace/data/p23_pewton/img224/<csv image name>. Missing images are listed in missing.csv.

    python scripts/replication/p23_pewton/fetch.py
"""
import glob, io, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, pandas as pd
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
W = Path("/workspace/data/p23_pewton"); OUT = W / "img224"; CACHE = Path("/workspace/data/shared/isic_cache")
FITZ_CSV = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
UA = {"User-Agent": "Mozilla/5.0"}


def res_crop(image, size=(224, 224)):          # verbatim logic of their res_crop
    width, height, _ = image.shape
    ratio = max(size[0] / width, size[1] / height)
    image = cv2.resize(image, (int(height * ratio), int(width * ratio)))
    width, height, _ = image.shape
    l = int(round(width / 2)) - int(round(size[0] / 2)); t = int(round(height / 2)) - int(round(size[1] / 2))
    return image[l:l + size[0], t:t + size[1]]


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def isic_image(name):
    m = re.match(r"ISIC(\d{4})_(\d+)_", name); iid = f"ISIC_{m.group(2)}"
    if (CACHE / f"{iid}.jpg").exists():
        return Image.open(CACHE / f"{iid}.jpg").convert("RGB")
    meta = json.loads(get(f"https://api.isic-archive.com/api/v2/images/{iid}/", 60))
    return Image.open(io.BytesIO(get(meta["files"]["full"]["url"], 180))).convert("RGB")


def one(args):
    name, url = args; p = OUT / name
    if p.exists():
        return name, "ok"
    for a in range(4):
        try:
            im = isic_image(name) if url is None else Image.open(io.BytesIO(get(url, 60))).convert("RGB")
            Image.fromarray(res_crop(np.asarray(im))).save(p, "JPEG", quality=95); return name, "ok"
        except Exception as e:
            err = repr(e)[:120]; time.sleep(3 * (a + 1))
    return name, err


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob(str(W / "csv" / "*.csv"))):
        d = pd.read_csv(f); d["csv"] = Path(f).stem; rows.append(d)
    D = pd.concat(rows); D.to_csv(W / "all_splits.csv", index=False)
    fz = pd.read_csv(io.BytesIO(get(FITZ_CSV)))
    flat = {re.sub(r"[^A-Za-z0-9]", "", str(u)) + ".jpg": u for u in fz["url"].dropna()}
    jobs = [(n, flat.get(n) if o == "fitzpatrick17k" else None) for n, o in zip(D.img_name, D.origin)]
    print("images", len(jobs), "fitz", sum(o == "fitzpatrick17k" for o in D.origin), "fitz urls found", sum(1 for n, u in jobs if u), flush=True)
    jobs = [(n, u) for n, u in dict(jobs).items() if not (u is None and not n.startswith("ISIC"))] + \
           [(n, None) for n in [] ]
    res = []
    with ThreadPoolExecutor(16) as ex:
        for k, r in enumerate(ex.map(one, jobs)):
            res.append(r)
            if k % 1000 == 0: print(k, flush=True)
    R = pd.DataFrame(res, columns=["img_name", "status"]); R[R.status != "ok"].to_csv(W / "missing.csv", index=False)
    print("FETCH_DONE ok", (R.status == "ok").sum(), "missing", (R.status != "ok").sum(), flush=True)
