"""Round 7 views (README): masked_zoom and ring_zoom for every BCN20000 image; armv3 encoder / pooling / D4. Lesion box from
masks224 (shared U-Net on the 224-squashed image), mapped to the full-resolution image; square crop of side max(w, h) x 1.3
(15 % margin per side), at least 1/4 of the image side, padded with the mean colour where it leaves the image."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/replication/arm_v3")]
import armv3
from wtss.utils import MEAN_RGB
W = Path("/workspace/data/p26_panderm"); IMG = W / "bcn/BCN20000/images"
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); M = dict(np.load(W / "masks224.npz")); N = len(df)
out = np.lib.format.open_memmap(W / "feats7.npy", mode="w+", dtype=np.float16, shape=(N, 2, 2048))  # masked_zoom, ring_zoom

def zoom(a, m, masked):
    H, Wd = a.shape[:2]; mm = np.asarray(Image.fromarray(m * 255).resize((Wd, H), Image.NEAREST)) > 127
    if masked: a = a.copy(); a[~mm] = np.asarray(MEAN_RGB, np.uint8)
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min() / 224, (ys.max() + 1) / 224, xs.min() / 224, (xs.max() + 1) / 224
    cy, cx = (y0 + y1) / 2 * H, (x0 + x1) / 2 * Wd; s = max(max(y1 - y0, x1 - x0) * 1.3, 0.25) * max(H, Wd)
    t, l = int(round(cy - s / 2)), int(round(cx - s / 2)); s = int(round(s))
    c = np.empty((s, s, 3), np.uint8); c[:] = np.asarray(MEAN_RGB, np.uint8)
    ty, tx, by, bx = max(t, 0), max(l, 0), min(t + s, H), min(l + s, Wd)
    c[ty - t:by - t, tx - l:bx - l] = a[ty:by, tx:bx]; return Image.fromarray(c)

m, tf = armv3._encoder()
for i in range(0, N, 32):
    names = df.image.iloc[i:i + 32]; ims = [np.asarray(Image.open(IMG / n).convert("RGB")) for n in names]
    for v, masked in ((0, True), (1, False)):
        x = torch.stack([tf(zoom(a, M[n], masked)) for a, n in zip(ims, names)]).cuda()
        out[i:i + len(names), v] = (sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8).float().cpu().numpy()
    if i % 3200 == 0: print(i, flush=True)
out.flush(); print("FEATS7_DONE", flush=True)
