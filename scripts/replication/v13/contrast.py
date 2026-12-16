"""v13 block R (docs/PREREGISTRATION_V13.md): lesion-to-adjacent-skin contrast of DermFM-Zero patch tokens.  Pure functions; no
model, no file I/O, so the tests can exercise them directly."""
import zlib
import numpy as np, torch
from PIL import Image
from torchvision import transforms

GRID, PATCH = 14, 16
LES_MIN, REF_MAX, DIL, MIN_CELLS = 0.75, 0.05, 2, 4
SHUF_SEED = 20261215


def mask_transform():
    """G's geometry (Resize 256 on the short edge, CenterCrop 224) with nearest-neighbour interpolation."""
    return transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.NEAREST), transforms.CenterCrop(224)])


def coverage(mask224):
    """224 x 224 binary -> 14 x 14 mean coverage, row-major (cell (r, c) = rows 16r..16r+15, cols 16c..16c+15) -> flat r*14+c."""
    m = np.asarray(mask224, np.float64); assert m.shape == (224, 224)
    return m.reshape(GRID, PATCH, GRID, PATCH).mean((1, 3)).reshape(-1)


def mask_coverage(mask_native, tf=None):
    """Native-resolution binary mask -> coverage over G's 224 crop."""
    tf = tf or mask_transform()
    im = Image.fromarray((np.asarray(mask_native) > 0).astype(np.uint8) * 255)
    return coverage(np.asarray(tf(im)) > 127)


def regions(cov):
    """(lesion cell indices, reference cell indices).  Reference: coverage <= 0.05 within a two-cell square (Chebyshev) dilation."""
    cov = np.asarray(cov).reshape(GRID, GRID); les = cov >= LES_MIN
    dil = np.zeros_like(les)
    for r, c in zip(*np.nonzero(les)):
        dil[max(r - DIL, 0):r + DIL + 1, max(c - DIL, 0):c + DIL + 1] = True
    ref = dil & (cov <= REF_MAX)
    return np.flatnonzero(les.reshape(-1)), np.flatnonzero(ref.reshape(-1))


def perm(key):
    """Deterministic label-free permutation of the 196 token positions for the shuffled control."""
    return np.random.default_rng([SHUF_SEED, zlib.crc32(str(key).encode())]).permutation(GRID * GRID)


def contrast(tokens, les, ref):
    """tokens: (196, D) tensor.  L2-normalise each token (floor 1e-12); coordinate-wise median (midpoint for even counts) of the
    lesion tokens minus that of the reference tokens."""
    t = tokens.double(); t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-12)
    li, ri = torch.as_tensor(les, dtype=torch.long, device=t.device), torch.as_tensor(ref, dtype=torch.long, device=t.device)
    return torch.quantile(t[li], 0.5, dim=0) - torch.quantile(t[ri], 0.5, dim=0)


def r_features(tokens, cov, key, fallback):
    """(R, R_shuffled, valid, n_lesion, n_reference).  Invalid -> R vectors returned as zeros here and zeroed again after the
    head's normalisation (the head uses `valid`)."""
    les, ref = regions(cov); D = tokens.shape[1]
    valid = (not fallback) and len(les) >= MIN_CELLS and len(ref) >= MIN_CELLS
    if not valid:
        z = torch.zeros(D, dtype=torch.float64); return z, z.clone(), False, len(les), len(ref)
    p = torch.as_tensor(perm(key), device=tokens.device)
    return contrast(tokens, les, ref), contrast(tokens[p], les, ref), True, len(les), len(ref)
