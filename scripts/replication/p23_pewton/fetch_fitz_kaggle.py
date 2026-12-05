"""Fitzpatrick17k part of the Pewton split from the Kaggle mirror asosenge/fitzpatrick17k (files
fitzpatrick17k/data/finalfitz17k/<md5hash>.jpg; the original source URLs are dead). CSV name = source URL with every
non-alphanumeric character removed (+ '.jpg'), compared without the http/https scheme and "www". Per-file Kaggle downloads only."""
import io, re, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fetch import W, FITZ_CSV, res_crop
D = pd.read_csv(W / "all_splits.csv"); names = sorted(set(D[D.origin == "fitzpatrick17k"].img_name))
fz = pd.read_csv(io.BytesIO(urllib.request.urlopen(FITZ_CSV).read()))
key = lambda u: re.sub(r"^https?(www)?", "", re.sub(r"[^A-Za-z0-9]", "", str(u)))
m = {key(u): h for u, h in zip(fz.url, fz.md5hash) if isinstance(u, str)}
got, miss = 0, []
for n in names:
    h = m.get(key(n[:-4])); p = W / "img224" / n
    if p.exists(): got += 1; continue
    if h is None: miss.append((n, "no url match")); continue
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run(["kaggle", "datasets", "download", "-d", "asosenge/fitzpatrick17k", "-f",
                            f"fitzpatrick17k/data/finalfitz17k/{h}.jpg", "-p", t, "-q"], capture_output=True, text=True)
        for z in Path(t).rglob("*.zip"): zipfile.ZipFile(z).extractall(t)
        fs = [x for x in Path(t).rglob("*") if x.is_file() and x.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if not fs: miss.append((n, (r.stderr or r.stdout)[:100])); continue
        f = fs[0]
        Image.fromarray(res_crop(np.asarray(Image.open(f).convert("RGB")))).save(p, "JPEG", quality=95); got += 1
pd.DataFrame(miss, columns=["img_name", "status"]).to_csv(W / "missing_fitz.csv", index=False)
print("FITZ_KAGGLE_DONE ok", got, "missing", len(miss), flush=True)
