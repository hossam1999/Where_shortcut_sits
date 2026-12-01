"""P12 (A63-P12): the 512-px image copy their code expects (`data/data.py`: default root_dir '/deconstructing-bias-skin-lesion/
isic-archive-512/', files '<id>.jpeg'). Their resizing rule is not released: shorter side -> 512 px, aspect ratio kept, bicubic,
JPEG quality 95. Only the images of the bias-1 trap sets (splits 1-10) are written."""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image
SRC = "/workspace/data/epvt/isic2019_plain"; DST = "/workspace/data/isic2019_512"; TS = "/workspace/third_party/bissoto_ag/trap_sets"
ids = sorted({i for f in glob.glob(f"{TS}/*_bias_1_*.csv") for i in pd.read_csv(f).image})


def one(i):
    out = f"{DST}/{i}.jpeg"
    if os.path.exists(out):
        return 0
    with Image.open(f"{SRC}/{i}.jpg") as im:
        im = im.convert("RGB"); w, h = im.size; s = 512 / min(w, h)
        im.resize((round(w * s), round(h * s)), Image.BICUBIC).save(out, quality=95)
    return 1


if __name__ == "__main__":
    with ProcessPoolExecutor(30) as ex:
        n = sum(ex.map(one, ids, chunksize=64))
    print("images", len(ids), "written", n)
