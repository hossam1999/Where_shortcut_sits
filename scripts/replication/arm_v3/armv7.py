"""Arm v7 as a reusable module — frozen on PanDerm validation on 2026-12-06 (p26_panderm README round 7): armv3 encoder, pooling
(last-4-block CLS+mean), D4 TTA and head (armv3.fit), with views [lesion-masked full frame || ring_zoom] (no unmasked full image).
ring_zoom = square crop around the lesion bounding box, side max(w, h) x 1.3 (15 % margin per side), at least 1/4 of the image
side, unmasked inside the crop, padded with the mean colour; the crop is taken at the image's own resolution."""
import numpy as np, torch
from PIL import Image
import armv3
from armv3 import fit  # noqa: F401  (same head)
from wtss.utils import MEAN_RGB


def ring_zoom(a, m):
    H, Wd = a.shape[:2]; m = np.asarray(m) > 0; h, w = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return Image.fromarray(a)
    y0, y1, x0, x1 = ys.min() / h, (ys.max() + 1) / h, xs.min() / w, (xs.max() + 1) / w
    cy, cx = (y0 + y1) / 2 * H, (x0 + x1) / 2 * Wd; s = max(max(y1 - y0, x1 - x0) * 1.3, 0.25) * max(H, Wd)
    t, l = int(round(cy - s / 2)), int(round(cx - s / 2)); s = int(round(s))
    c = np.empty((s, s, 3), np.uint8); c[:] = np.asarray(MEAN_RGB, np.uint8)
    ty, tx, by, bx = max(t, 0), max(l, 0), min(t + s, H), min(l + s, Wd)
    c[ty - t:by - t, tx - l:bx - l] = a[ty:by, tx:bx]; return Image.fromarray(c)


def features(images, masks, batch=32):
    """images: N x H x W x 3 uint8; masks: N lesion masks (>0 = lesion). Returns N x 4096 float32 = [masked || ring_zoom]."""
    m, tf = armv3._encoder(); out = []
    for view in ("masked", "ring_zoom"):
        F = []
        for i in range(0, len(images), batch):
            ims = [np.asarray(x) for x in images[i:i + batch]]; mm = masks[i:i + batch]
            pil = [Image.fromarray(armv3.mask_image(x, k)) for x, k in zip(ims, mm)] if view == "masked" else [ring_zoom(x, k) for x, k in zip(ims, mm)]
            x = torch.stack([tf(p) for p in pil]).cuda()
            F.append((sum(armv3._clsmean4(m, T(x)) for T in armv3.D4) / 8).float().cpu().numpy())
        out.append(np.concatenate(F))
    return np.concatenate(out, 1).astype(np.float32)
