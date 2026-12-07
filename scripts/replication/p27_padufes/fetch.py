"""PAD-UFES-20: metadata.csv from the official Mendeley record (zr7vgbcyr2 v1, sha256 checked); images from the Kaggle mirror
mahdavi1202/skin-cancer (the official image archive is not reachable by API: Mendeley's zip cache returns 403), one file at a time,
resized to 512 px on the longer side (aspect kept, LANCZOS), saved as JPEG q95, the PNG deleted (disk). Images matched to the
metadata by img_id.   python fetch.py"""
import hashlib, os, subprocess, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from PIL import Image
W = Path("/workspace/data/p27_padufes"); IM = W / "img512"; IM.mkdir(parents=True, exist_ok=True)
META = "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/fa850265-57da-48f0-ba3e-998b3e44b1f6/file_downloaded"
SHA = "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"
if not (W / "metadata.csv").exists():   # fetched with curl -L (urllib does not follow the redirect); sha256 checked below
    raise SystemExit("fetch metadata.csv with: curl -sL -A Mozilla/5.0 -o metadata.csv " + META)
assert hashlib.sha256((W / "metadata.csv").read_bytes()).hexdigest() == SHA
if False:
    b = urllib.request.urlopen(urllib.request.Request(META, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
    assert hashlib.sha256(b).hexdigest() == SHA, "metadata sha256 mismatch"; (W / "metadata.csv").write_bytes(b)
md = pd.read_csv(W / "metadata.csv"); print("metadata", md.shape, md.diagnostic.value_counts().to_dict(), flush=True)
import time
names, tok, LST = [], None, W / "mirror_files.txt"
while not LST.exists():
    cmd = ["kaggle", "datasets", "files", "-d", "mahdavi1202/skin-cancer", "--page-size", "200", "--csv"] + (["--page-token", tok] if tok else [])
    for t in range(20):   # rate limit: back off and retry
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0: break
        time.sleep(60 * (t + 1))
    out = r.stdout.splitlines()
    tok = out[0].split("=", 1)[1].strip() if out and out[0].startswith("Next Page Token") else None
    names += [l.split(",")[0] for l in out if l.endswith(tuple("0123456789")) and ".png" in l]
    if not tok: LST.write_text("\n".join(names))
names = LST.read_text().split("\n")
want = set(md.img_id); paths = {Path(n).name: n for n in names if Path(n).name in want}
print("mirror files", len(names), "matched", len(paths), "of", len(want), flush=True)

def get(name):
    dst = IM / (Path(name).stem + ".jpg")
    if dst.exists(): return True
    with tempfile.TemporaryDirectory(dir=W) as td:
        import time
        for t in range(12):   # Kaggle rate limit: back off and retry
            r = subprocess.run(["kaggle", "datasets", "download", "-d", "mahdavi1202/skin-cancer", "-f", paths[name], "-p", td, "-q"], capture_output=True)
            fs = [p for p in Path(td).rglob("*") if p.is_file()]
            if fs: break
            time.sleep(30 * (t + 1))
        if not fs: return False
        f = fs[0]
        if f.suffix == ".zip":
            subprocess.run(["unzip", "-q", "-o", str(f), "-d", td], check=True); f.unlink(); f = next(Path(td).rglob("*.png"))
        im = Image.open(f).convert("RGB"); s = 512 / max(im.size)
        if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(dst, quality=95); return True

with ThreadPoolExecutor(2) as ex: ok = list(ex.map(get, sorted(paths)))
print("PAD_FETCH_DONE ok", sum(ok), "failed", len(ok) - sum(ok), flush=True)
