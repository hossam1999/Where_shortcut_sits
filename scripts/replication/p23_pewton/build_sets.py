"""Static training/validation sets for the three Pewton models (their notebook builds them once): clean = original images;
binary / realistic = every train and val image with one random DCA mask (random.seed(72)). Writes
/workspace/data/p23_pewton/sets/{binary,realistic}/<img_name> (JPEG q95)."""
import random, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent)); import dca
W = Path("/workspace/data/p23_pewton")
masks = sorted((W / "dca_masks" / "train" / "mel").glob("*.png"))
D = pd.read_csv(W / "all_splits.csv"); D = D[D.csv.str.startswith(("train", "val"))]
have = {p.name for p in (W / "img224").iterdir()}
names = [n for n in D.img_name if n in have]
for kind in ("binary", "realistic"):
    random.seed(72); (W / "sets" / kind).mkdir(parents=True, exist_ok=True)
    for n in names:
        m = np.asarray(Image.open(masks[random.randrange(len(masks))])); m = np.repeat(m[..., None], 3, -1)
        img = np.asarray(Image.open(W / "img224" / n).convert("RGB"))
        out = dca.augment_dca(img, m, blur_type="erode") if kind == "realistic" else dca.augment_binary_dca(img, m)
        Image.fromarray(out).save(W / "sets" / kind / n, "JPEG", quality=95)
    print(kind, len(names), flush=True)
