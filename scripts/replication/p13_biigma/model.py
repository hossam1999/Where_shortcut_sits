"""BIIGMA-Net (MICCAI 2025) re-implemented in PyTorch from the paper (Sec. 2, Eqs. 1-9), with the code base
(`BIGMA_HAM_4H.ipynb` @ dff308f) for details the paper leaves open. Mapping: README.md in this folder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SE(nn.Module):
    """Squeeze-and-excitation, reduction 16, he-normal 1x1 convs without bias (notebook `SqueezeExcitation`)."""
    def __init__(self, c, r=16):
        super().__init__()
        self.sq = nn.Conv2d(c, c // r, 1, bias=False)
        self.ex = nn.Conv2d(c // r, c, 1, bias=False)
        for m in (self.sq, self.ex):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.ex(F.relu(self.sq(s))))


class Projection(nn.Module):
    """One MICA head P_k = 1x1 conv (+ReLU, no bias) + SE (paper Sec. 2.1; notebook `FeatureProjectionLayer`)."""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 1, bias=False)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
        self.se = SE(c_out)

    def forward(self, x):
        return self.se(F.relu(self.conv(x)))


class Head(nn.Module):
    """Classification head G = global average pooling + linear (he-normal) (notebook `ClassificationHead`)."""
    def __init__(self, c, n_classes):
        super().__init__()
        self.fc = nn.Linear(c, n_classes)
        nn.init.kaiming_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(x.mean((2, 3)))


def rbf_hsic(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    """Eqs. 1-2: HSIC between two feature blocks (B,C,H,W) with an RBF kernel over the HW positions.
    Features are mean-normalised over positions (r-hat, paper); K = exp(-||r_i - r_j||^2 / 2 sigma^2); HSIC = tr(K1 C K2 C)/(HW)^2.
    Returns the batch mean."""
    B, C, H, W = a.shape
    n = H * W
    x = a.flatten(2).transpose(1, 2); y = b.flatten(2).transpose(1, 2)          # (B, n, C)
    x = x - x.mean(1, keepdim=True); y = y - y.mean(1, keepdim=True)
    K1 = torch.exp(-torch.cdist(x, x).pow(2) / (2 * sigma ** 2))
    K2 = torch.exp(-torch.cdist(y, y).pow(2) / (2 * sigma ** 2))
    Cm = torch.eye(n, device=a.device, dtype=a.dtype) - 1.0 / n
    K1c, K2c = Cm @ K1 @ Cm, Cm @ K2 @ Cm
    return ((K1c * K2c).sum((1, 2)) / n ** 2).mean()


def prune_and_map(s: torch.Tensor) -> torch.Tensor:
    """Eq. 5 with the text's pruning rule: drop channels whose spatial variance is below the mean variance (per image), then
    M = sigmoid(channel mean of the kept channels). s: (B,C,H,W) -> M (B,1,H,W)."""
    var = s.var((2, 3), unbiased=False, keepdim=True)                     # (B,C,1,1)
    keep = (var > var.mean(1, keepdim=True)).float()
    mean = (s * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1.0)
    return torch.sigmoid(mean)


def vector_sampling(R: torch.Tensor, M: torch.Tensor, gen: torch.Generator = None) -> torch.Tensor:
    """Sec. 2.2: H_i = M_i * R_i + M_inv_i * Theta_i, Theta = background vectors (M_inv * R) of the whole batch, drawn by a random
    permutation of all positions (notebook `VectorSamplingLayer`)."""
    B, C, H, W = R.shape
    bg = ((1 - M) * R).permute(0, 2, 3, 1).reshape(-1, C)
    perm = torch.randperm(bg.shape[0], device=R.device, generator=gen)
    theta = bg[perm].reshape(B, H, W, C).permute(0, 3, 1, 2)
    return M * R + (1 - M) * theta


class DenseNetTaps(nn.Module):
    """torchvision DenseNet-121 (ImageNet) with the three exits the code base uses: Keras `pool3_relu`, `pool4_relu`, `relu`
    = the ReLU inside transition2 (28x28x512), inside transition3 (14x14x1024) and after norm5 (7x7x1024)."""
    def __init__(self):
        super().__init__()
        f = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1).features
        self.stem = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0, f.denseblock1, f.transition1, f.denseblock2)
        self.t2_pre = nn.Sequential(f.transition2.norm, f.transition2.relu)
        self.t2_post = nn.Sequential(f.transition2.conv, f.transition2.pool, f.denseblock3)
        self.t3_pre = nn.Sequential(f.transition3.norm, f.transition3.relu)
        self.t3_post = nn.Sequential(f.transition3.conv, f.transition3.pool, f.denseblock4)
        self.final = nn.Sequential(f.norm5, nn.ReLU(inplace=False))

    def forward(self, x):
        e1 = self.t2_pre(self.stem(x))
        e2 = self.t3_pre(self.t2_post(e1))
        R = self.final(self.t3_post(e2))
        return [e1, e2], R


class BIIGMA(nn.Module):
    def __init__(self, n_classes=7, heads=3, adapter_width=256):
        super().__init__()
        self.backbone = DenseNetTaps()
        # adapters A = 1x1 conv + max-pool to the last block's size (paper Sec. 2.2 / Fig. 2: //4, //2, 1x1); width = U4
        self.adapters = nn.ModuleList([nn.Conv2d(512, adapter_width, 1), nn.Conv2d(1024, adapter_width, 1),
                                       nn.Conv2d(1024, adapter_width, 1)])
        self.pools = [4, 2, 1]
        self.heads = nn.ModuleList([Projection(1024, 1024) for _ in range(heads)])
        self.G = Head(1024 * heads, n_classes)

    def mica(self, R):
        rs = [h(R) for h in self.heads]
        return rs, torch.cat(rs, 1)                                            # Eq. 4

    def forward(self, x, sample=False, gen=None):
        x = x.float() / 255.0                                                  # paper: normalised by 1/255
        exits, R = self.backbone(x)
        out = {"R": R}
        rs, rca = self.mica(R)
        out["heads"], out["logits"], out["feat"] = rs, self.G(rca), rca.mean((2, 3))
        if sample:
            S = torch.cat([F.max_pool2d(a(e), p) if p > 1 else a(e)
                           for a, e, p in zip(self.adapters, exits + [R], self.pools)], 1)
            M = prune_and_map(S)
            Hs = vector_sampling(R, M, gen)
            _, hca = self.mica(Hs)                                             # Eq. 7, the same MICA block
            out["logits_aug"], out["M"] = self.G(hca), M
        return out

    def head_weights(self):
        return [p for h in self.heads for p in h.parameters()]


class Baseline(nn.Module):
    """'the backbone without enhancements': DenseNet-121 + the same head G (GAP + linear)."""
    def __init__(self, n_classes=7):
        super().__init__()
        self.backbone = DenseNetTaps()
        self.G = Head(1024, n_classes)

    def forward(self, x, sample=False, gen=None):
        x = x.float() / 255.0
        _, R = self.backbone(x)
        return {"R": R, "logits": self.G(R), "feat": R.mean((2, 3))}


def wce(logits, y, weights):
    """Eq. 8 L_WCE: per-sample cross-entropy x (inverse class frequency of its class), averaged (notebook `WeightedXCE`)."""
    return (F.cross_entropy(logits, y, reduction="none") * weights[y]).mean()


def l_indep(heads, sigma, head_params):
    """Eq. 3: (1/K^2) sum_{i != j} HSIC(r_i, r_j) + lambda (=1) * L2 of the projection-head weights (mean of squares, notebook
    `WeightRegularizationLoss`)."""
    K = len(heads)
    h = sum(rbf_hsic(heads[i], heads[j], sigma) for i in range(K) for j in range(K) if i != j) / K ** 2
    n = sum(p.numel() for p in head_params)
    l2 = sum(p.pow(2).sum() for p in head_params) / n
    return h + 1.0 * l2
