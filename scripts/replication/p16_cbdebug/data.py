"""CBDebug (ICLR 2026) on the ISIC trap sets — data.

Trap sets: Bissoto et al. (2020), alceubissoto/debiasing-skin @ f93c865, `trap-sets/isic_annotated_{train,test}{k}.csv`, k = 1..5.
Validation / test = DISC's rule (CBDebug "follows the setup from DISC"): train_test_split(range(len(test_csv)), test_size=0.8,
random_state=0) -> 20 % validation, 80 % test (disc/dataset/isic_dataset.py @ d9865a8).
Images: the ISIC 2018 Task 1-2 training images, fetched by id from the ISIC archive API v2 (the challenge S3 zips are gone) and
passed once through BioMedCLIP's preprocessing geometry (resize shortest side to 224, bicubic; centre crop 224); cached uint8.

    python scripts/replication/p16_cbdebug/data.py
"""
import io, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

W = Path("/workspace/data/p16_cbdebug")
TRAP = "https://raw.githubusercontent.com/alceubissoto/debiasing-skin/f93c865/trap-sets"
ARTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
S = 224


def splits():
    W.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in range(1, 6):
        tr = pd.read_csv(f"{TRAP}/isic_annotated_train{k}.csv")
        te = pd.read_csv(f"{TRAP}/isic_annotated_test{k}.csv")
        iv, it = train_test_split(np.arange(len(te)), test_size=0.8, random_state=0)
        out[k] = {"train": tr, "val": te.iloc[iv], "test": te.iloc[it]}
        for s, d in out[k].items():
            d.to_csv(W / f"split{k}_{s}.csv", index=False)
    return out


def _fetch(iid):
    for a in range(5):
        try:
            meta = json.load(urllib.request.urlopen(f"https://api.isic-archive.com/api/v2/images/{iid}/", timeout=60))
            raw = urllib.request.urlopen(meta["files"]["full"]["url"], timeout=120).read()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size; r = S / min(w, h)
            im = im.resize((max(S, round(w * r)), max(S, round(h * r))), Image.BICUBIC)
            w, h = im.size; l, t = (w - S) // 2, (h - S) // 2
            return iid, np.asarray(im.crop((l, t, l + S, t + S)), np.uint8)
        except Exception:
            time.sleep(5 * (a + 1))
    return iid, None


def images(ids):
    f = W / "images224.npz"
    if f.exists():
        return
    out, bad = {}, []
    with ThreadPoolExecutor(16) as ex:
        for n, (iid, x) in enumerate(ex.map(_fetch, ids), 1):
            if x is None:
                bad.append(iid)
            else:
                out[iid] = x
            if n % 200 == 0:
                print("fetched", n, "/", len(ids), "failed", len(bad), flush=True)
    ids_ok = sorted(out)
    np.savez(f, ids=np.array(ids_ok), X=np.stack([out[i] for i in ids_ok]))
    json.dump({"n": len(ids_ok), "failed": bad}, open(W / "images_summary.json", "w"), indent=1)
    print("done", len(ids_ok), "failed", bad, flush=True)


def load():
    z = np.load(W / "images224.npz")
    pos = {i: k for k, i in enumerate(z["ids"])}
    sp = {k: {s: pd.read_csv(W / f"split{k}_{s}.csv") for s in ("train", "val", "test")} for k in range(1, 6)}
    return z["X"], pos, sp


def image_id(name):
    return Path(str(name)).stem


if __name__ == "__main__":
    sp = splits()
    ids = sorted({image_id(n) for k in sp for s in sp[k] for n in sp[k][s]["image"]})
    print({k: {s: len(d) for s, d in v.items()} for k, v in sp.items()}, "unique images", len(ids), flush=True)
    print("columns", list(sp[1]["train"].columns), flush=True)
    images(ids)
