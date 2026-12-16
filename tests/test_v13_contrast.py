import sys
from pathlib import Path
import numpy as np, torch, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/replication/v13"))
import contrast as K


def test_coverage_corners_row_major():
    for (r0, c0), idx in (((0, 0), 0), ((0, 208), 13), ((208, 0), 182), ((208, 208), 195), ((16, 32), 16)):
        m = np.zeros((224, 224), bool); m[r0:r0 + 16, c0:c0 + 16] = True
        cov = K.coverage(m); assert cov[idx] == 1 and cov.sum() == 1


def test_mask_transform_matches_image_geometry():
    from torchvision import transforms
    tf_img = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    a = np.zeros((450, 600), np.uint8); a[100:200, 300:420] = 255           # HAM-like 600 x 450
    from PIL import Image
    img = np.asarray(tf_img(Image.fromarray(np.stack([a] * 3, -1)))).mean(-1) > 127
    msk = np.asarray(K.mask_transform()(Image.fromarray(a))) > 127
    assert (img != msk).mean() < 0.01 and msk.shape == (224, 224)


def test_regions_dilation_and_thresholds():
    cov = np.zeros((14, 14)); cov[6:8, 6:8] = 1.0; cov[5, 6] = 0.5; cov[9, 9] = 0.04; cov[10, 10] = 0.0
    les, ref = K.regions(cov)
    assert set(les) == {6 * 14 + 6, 6 * 14 + 7, 7 * 14 + 6, 7 * 14 + 7}
    R = set(ref); assert 5 * 14 + 6 not in R and 9 * 14 + 9 in R and 10 * 14 + 10 not in R and 4 * 14 + 4 in R
    assert len(R) == 6 * 6 - 4 - 1


def test_contrast_median_midpoint_and_l2():
    t = torch.zeros(196, 2, dtype=torch.float64); t[:, 0] = 1
    t[0] = torch.tensor([3., 4.]); t[1] = torch.tensor([0., 2.])                  # normalised: (.6,.8), (0,1)
    t[2] = torch.tensor([1., 0.]); t[3] = torch.tensor([1., 0.])
    r = K.contrast(t, [0, 1], [2, 3])
    assert torch.allclose(r, torch.tensor([0.3 - 1.0, 0.9 - 0.0], dtype=torch.float64))


def test_invalid_and_fallback_zero():
    t = torch.randn(196, 8)
    cov = np.zeros(196); cov[:3] = 1
    R, Rs, v, nl, nr = K.r_features(t, cov, "k", False); assert not v and nl == 3 and R.abs().sum() == 0
    cov = np.zeros((14, 14)); cov[5:8, 5:8] = 1
    R, Rs, v, *_ = K.r_features(t, cov.reshape(-1), "k", True); assert not v and R.abs().sum() == 0
    R, Rs, v, nl, nr = K.r_features(t, cov.reshape(-1), "k", False); assert v and nl == 9 and nr == 7 * 7 - 9


def test_shuffle_deterministic_label_free_and_size_preserving():
    assert (K.perm("a") == K.perm("a")).all() and not (K.perm("a") == K.perm("b")).all()
    assert sorted(K.perm("a")) == list(range(196))
    t = torch.randn(196, 8); cov = np.zeros((14, 14)); cov[5:8, 5:8] = 1
    R, Rs, v, *_ = K.r_features(t, cov.reshape(-1), "img1", False)
    p = torch.as_tensor(K.perm("img1")); les, ref = K.regions(cov)
    assert torch.allclose(Rs, K.contrast(t[p], les, ref)) and not torch.allclose(R, Rs)


def test_outlier_robustness_of_median():
    t = torch.zeros(196, 4, dtype=torch.float64); t[:, 0] = 1
    les = list(range(9)); ref = list(range(20, 40)); base = K.contrast(t, les, ref)
    t2 = t.clone(); t2[0] = torch.tensor([0., 0., 0., 1.]); assert torch.allclose(K.contrast(t2, les, ref), base)
