"""v4 development location benchmark (2026-12-06; no paper's test image is used). BCN20000 images that are in their train split AND
in lesion-disjoint folds 6-9 (never a test fold of any re-split, never their val/test). Binary malignant vs benign
(binary_label); lesion-grouped 60/20/20 dev train / dev val / dev test (GroupShuffleSplit, seed 0). Same synthetic artifact and
protocol as the thesis location tests: black disc 27 px on the 224 x 224 squashed image (masks224 = shared U-Net), outside
(overlap <= 0.02) / inside (>= 0.95), only images feasible for both; presence train_corr (dev train) and test_rev (dev val,
dev test), wtss.synthetic seed 0. Features = armv3.features for every dev image (clean) and every disc-present image per variant,
all from the same 224 squashed source.   python v4_devloc.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import GroupShuffleSplit
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
from wtss.synthetic import find_best_placements_for_mask, presence_vector
import r5lib as L
W = Path("/workspace/data/p26_panderm"); OUT = W / "v4dev"; OUT.mkdir(exist_ok=True); D = 27
df = L.df; M = dict(np.load(W / "masks224.npz"))
keep = np.flatnonzero((df.split == "train").to_numpy() & np.isin(L.fold_of, [6, 7, 8, 9]))
d = df.iloc[keep].reset_index(drop=True); d["gi"] = keep
place, feas = {}, []
for n in d.image:
    p = find_best_placements_for_mask(M[n], n, [0.0, 1.0], D, D); place[n] = p
    feas.append(p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95)
d = d[np.array(feas)].reset_index(drop=True); y = d.binary_label.to_numpy().astype(int)
g = d.lesion_id.fillna(d.isic_id).to_numpy()
tr, rest = next(GroupShuffleSplit(1, test_size=0.4, random_state=0).split(d, y, g))
va, te = next(GroupShuffleSplit(1, test_size=0.5, random_state=0).split(rest, y[rest], g[rest])); va, te = rest[va], rest[te]
d["dev"] = ""; d.loc[tr, "dev"] = "train"; d.loc[va, "dev"] = "val"; d.loc[te, "dev"] = "test"
d["present"] = False
for s, env in (("train", "train_corr"), ("val", "test_rev"), ("test", "test_rev")):
    m = (d.dev == s).to_numpy(); d.loc[m, "present"] = presence_vector(d.image[m].tolist(), y[m], 0, env)
d.to_csv(OUT / "devloc.csv", index=False)
print({s: (int((d.dev == s).sum()), round(float(d[(d.dev == s) & (d.binary_label == 1)].present.mean()), 2), round(float(d[(d.dev == s) & (d.binary_label == 0)].present.mean()), 2)) for s in ("train", "val", "test")}, flush=True)
import armv3
IMG = W / "bcn/BCN20000/images"
base = [np.asarray(Image.open(IMG / n).convert("RGB").resize((224, 224), Image.BILINEAR)) for n in d.image]
np.save(OUT / "clean.npy", armv3.features(base, [M[n] for n in d.image]).astype(np.float16)); print("clean done", flush=True)
pi = np.flatnonzero(d.present.to_numpy())
for v, key in (("outside", "0.00"), ("inside", "1.00")):
    ims = []
    for i in pi:
        im = Image.fromarray(base[i]); x, yy = place[d.image[i]][key]["x"], place[d.image[i]][key]["y"]
        ImageDraw.Draw(im).ellipse([x, yy, x + D - 1, yy + D - 1], fill=(0, 0, 0)); ims.append(np.asarray(im))
    F = armv3.features(ims, [M[d.image[i]] for i in pi]).astype(np.float16)
    np.save(OUT / f"disc_{v}.npy", F); np.save(OUT / "present_idx.npy", pi); print(v, "done", F.shape, flush=True)
print("DEVLOC_DONE", flush=True)
