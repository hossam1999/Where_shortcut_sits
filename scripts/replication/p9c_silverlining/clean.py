"""P9c (A63-P9c): the paper's correction (Eqs. 6, 13, 14; Supp. B.1, B.3) and the code's way of writing corrected images.

No function here reads the class or bias label of a validation / test image: the spatial correction depends only on the image and
the fixed union; the spectral correction additionally on a reference drawn from the TRAINING pool (`pick_refs`).
"""
import numpy as np
import torch
from model import patchify, unpatchify

EPS_LOG = 1e-8


def log_mag(x):
    """h_f = log M(x), M = |fftshift(fft2(x))| (Eqs. 7-9; the paper's log, floored at 1e-8 against log 0)."""
    F = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    return torch.log(torch.clamp(F.abs(), min=EPS_LOG))


@torch.no_grad()
def class_union(scores, labels, bias_labels, k, d_y):
    """Eq. 6 + Eq. 13. scores: (n, N) per-image patch scores; d_y: 'all' (every image of class y) or 'shortcut' (the
    shortcut-carrying images of class y, A63-P9c C1). Returns dict(per_class, union)."""
    per = {}
    for c in sorted(torch.unique(labels).tolist()):
        m = labels == c
        if d_y == "shortcut":
            m = m & (bias_labels != 0)
        mean = scores[m].double().mean(0)
        per[int(c)] = sorted(torch.topk(mean, k).indices.tolist())
    union = sorted(set(i for v in per.values() for i in v))
    return {"per_class": per, "union": union}


def spatial_clean(x, union, p, fill=0.0):
    """Mask the union patches identically on every image (normalised space; fill 0 = the code's process_patches)."""
    P = patchify(x.clone(), p)
    if union:
        P[:, union] = fill
    return unpatchify(P, p)


def spectral_clean(x, x_ref, union, p, beta):
    """Eq. 14 on the magnitude spectrum: |F| patches in the union -> beta |F| + (1-beta) |F_ref|, own phase kept, back to the
    image (real part, as the code)."""
    F = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    Fr = torch.fft.fftshift(torch.fft.fft2(x_ref.float()), dim=(-2, -1))
    mag, ph, mag_r = F.abs(), torch.angle(F), Fr.abs()
    M = patchify(mag, p)
    if union:
        Mr = patchify(mag_r, p)
        M[:, union] = beta * M[:, union] + (1 - beta) * Mr[:, union]
    mag2 = unpatchify(M, p)
    G = mag2 * torch.exp(1j * ph)
    return torch.real(torch.fft.ifft2(torch.fft.ifftshift(G, dim=(-2, -1))))


def pick_refs(n, pool_labels, own_labels, gen):
    """Reference index (into the unbiased training pool) for n images. own_labels given -> a different class (Supp. B.3, training
    images); None -> any class (validation / test images, whose class is not read; or every split under C2 = 'one_rule')."""
    pool_labels = pool_labels.cpu()
    out = torch.empty(n, dtype=torch.long)
    if own_labels is None:
        return torch.randint(len(pool_labels), (n,), generator=gen)
    own_labels = own_labels.cpu()
    by_c = {int(c): torch.nonzero(pool_labels == c).flatten() for c in torch.unique(pool_labels)}
    for i in range(n):
        cand = torch.cat([v for c, v in by_c.items() if c != int(own_labels[i])])
        out[i] = cand[torch.randint(len(cand), (1,), generator=gen)]
    return out


def write_as_code(x):
    """The code's MemmappedDataset.set_batch(normalize='b c h w -> 1 1 1 1'): min-max over the whole batch, x255, uint8 (truncation).
    Returns uint8 (b,3,H,W) on CPU; reading back = ToTensor + ImageNet Normalize (data.normalize)."""
    x = x.float()
    lo, hi = x.min(), x.max()
    y = (x - lo) / (hi - lo)
    return (y * 255).cpu().numpy().astype(np.uint8)
