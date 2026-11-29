"""A52 unit tests for the paper-version SilverLining cleaning (third_party/silverlining/paper_cleaning.patch), run on CPU in their
environment:   /workspace/envs/silverlining/bin/python -m pytest -q scripts/replication/p9_paper_cleaning_test.py
1. the spatial mask is identical on every image and touches exactly the union patches;
2. the spectral blend changes only the union patches of the magnitude spectrum, at the same positions on every image;
3. the cleaning of validation / test images never reads a bias label (key removed, or poisoned: identical output) and does not
   depend on the image's own class label;
4. the class union reads only 'img' and 'label' and is the union of the per-class top-k of the class-mean attention.
"""
import os, sys, types
import pytest, torch
CLONE = os.environ.get("SLVR_A52_CLONE", "/workspace/third_party/silverlining_a52")
sys.path.insert(0, CLONE)
os.environ["SLVR_PAPER_CLEAN"] = "1"
from engine import slvr_paper
from engine.networks import patchify

P, S = 14, 224


def _imgs(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, S, S, generator=g)


def test_spatial_identical_mask():
    x = _imgs(); u = [3, 40, 200]
    y = slvr_paper.spatial_clean(x, u, P)
    ch = patchify((y != x).float(), patch_size=P).flatten(2).amax(-1)          # (n, patches): any pixel changed in the patch
    assert (ch == ch[0]).all(), "mask differs between images"
    assert set(torch.nonzero(ch[0]).flatten().tolist()) <= set(u)
    assert (patchify(y, patch_size=P)[:, u] == 0).all()
    assert torch.equal(patchify(y, patch_size=P)[:, [i for i in range(256) if i not in u]],
                       patchify(x, patch_size=P)[:, [i for i in range(256) if i not in u]])


def test_spectral_changes_union_only():
    x, r = _imgs(4, 1), _imgs(4, 2); u = [100, 137]
    mag = lambda z: torch.abs(torch.fft.fftshift(torch.fft.fft2(z), dim=(-2, -1)))
    # (a) the blend itself touches exactly the union patches, at the same positions on every image
    b = slvr_paper.blend_mag(mag(x), mag(r), u, P, 0.95)
    ch = (patchify(b, patch_size=P) != patchify(mag(x), patch_size=P)).flatten(2).any(-1)
    assert (ch == ch[0]).all() and set(torch.nonzero(ch[0]).flatten().tolist()) == set(u)
    # (b) after the inverse FFT (real part) the change lies in the union and its point-mirrored frequencies, same on every image
    y = slvr_paper.spectral_clean(x, r, u, P, 0.95)
    m = torch.zeros(S, S, dtype=torch.bool)
    for k in u:
        i0, j0 = (k // 16) * P, (k % 16) * P; m[i0:i0 + P, j0:j0 + P] = True
    mir = m | torch.roll(torch.flip(m, dims=(0, 1)), shifts=(1, 1), dims=(0, 1))     # (i, j) <-> (-i, -j) about the fftshift centre
    d = (mag(y) - mag(x)).abs() > 1e-4 * mag(x).abs().amax()
    assert not d[..., ~mir].any(), "spectral change outside the union and its mirror"


class _FakeModel(torch.nn.Module):
    patch_size = P

    def forward(self, x):
        b = x.shape[0]; s = patchify(x, patch_size=P).flatten(2).mean(-1)      # attention ~ patch brightness
        return {"attn_wts": [s[:, None, :].expand(b, 4, 256)]}


def _debiaser(cls_name):
    from engine import z6_silver_lining as Z
    d = Z.__dict__[cls_name].__new__(Z.__dict__[cls_name])
    torch.nn.Module.__init__(d)
    d.model, d.device = _FakeModel(), "cpu"
    d.args = types.SimpleNamespace(k_spatial=1 / 128, k_spectral=1 / 256, alpha=0.95)
    d._union = {"union": [5, 77, 140]}; d._n_b = 4; d._gen = torch.Generator().manual_seed(0)
    return d


@pytest.mark.parametrize("cls_name", ["SpatialDebiaser", "SpectralDebiaser"])
@pytest.mark.parametrize("split", ["valid", "test", "test_counter"])
def test_no_bias_label_at_test(cls_name, split):
    d = _debiaser(cls_name); d._split = split
    x = _imgs(6, 3); lab = torch.tensor([0, 1, 0, 1, 0, 1])
    outs = []
    for bias in (torch.tensor([0, 1, 2, 3, 0, 0]), torch.tensor([3, 3, 3, 3, 0, 0]), None):
        jb = {"img": x.clone(), "label": lab.clone()}
        if bias is not None:
            jb["bias_label"] = bias
        d._gen = torch.Generator().manual_seed(0)
        outs.append(d.paper_debias(jb)[:4])
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
    jb = {"img": x.clone(), "label": torch.tensor([1, 0, 1, 0, 0, 1])}   # own labels flipped, same reference-pool labels
    d._gen = torch.Generator().manual_seed(0)
    assert torch.equal(d.paper_debias(jb)[:4], outs[0]), "test-time cleaning depends on the image's own label"


def test_class_union_reads_img_and_label_only():
    x = _imgs(8, 4); x[:4, :, :P, :P] += 10; x[4:, :, :P, -P:] += 10   # class 0 bright top-left, class 1 bright top-right
    y = torch.tensor([0] * 4 + [1] * 4)
    dl = [{"img": x[:4], "label": y[:4]}, {"img": x[4:], "label": y[4:]}]   # no bias_label key
    info = slvr_paper.class_union(_FakeModel(), dl, 1 / 128, spectral=False, device="cpu")
    assert info["k"] == 2 and 0 in info["per_class"]["0"] and 15 in info["per_class"]["1"]
    assert info["union"] == sorted(set(info["per_class"]["0"]) | set(info["per_class"]["1"])) and len(info["union"]) <= 4
