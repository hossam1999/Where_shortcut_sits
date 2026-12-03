"""P9c (A63-P9c): networks.

- `FeatureExtractor`: the released code's ResNet-18 (`engine/networks.py` FeatureExtractor: torchvision ResNet-18 layers with the
  stem replaced by a 3x3 stride-1 conv + BN + ReLU and no max-pool; random init; GAP -> 512). Used as phi (Eq. 1) and as the
  classifier backbone (`networks.ResNet18`: linear head on the 512-d feature).
- `PaperDebiaser`: Eqs. 1-5 of the paper exactly: patches -> phi -> ONE attention operation a = (hWq)(hWk)^T / sqrt(d_k),
  alpha = softmax(a), o = alpha (hWv), z = mean_i o_i, linear layer. No position embedding / extra layers / heads / MLP / norm
  (the released 3-layer 4-head block is a code difference, not used: paper wins).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class FeatureExtractor(nn.Module):
    def __init__(self, in_channel=3):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.layer0 = nn.Sequential(nn.Conv2d(in_channel, 64, kernel_size=3, stride=1, padding=1, bias=False), r.bn1, r.relu)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.layer0(x)))))
        return x.mean(dim=(2, 3))


class Classifier(nn.Module):
    """The code's `networks.ResNet18` (class head only; the bias head is never used by ERM / Slvr_ERM)."""
    def __init__(self, num_classes=2):
        super().__init__()
        self.feature_extractor = FeatureExtractor()
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.fc(self.feature_extractor(x))


def patchify(img, p):
    """b c (h p1) (w p2) -> b (h w) c p1 p2 (the code's einops pattern, row-major patch index)."""
    b, c, H, W = img.shape
    x = img.reshape(b, c, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (H // p) * (W // p), c, p, p)


def unpatchify(patches, p):
    b, n, c, _, _ = patches.shape
    h = w = int(round(n ** 0.5))
    x = patches.reshape(b, h, w, c, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c, h * p, w * p)


class Attention(nn.Module):
    """Eqs. 2-4: single attention, bias-free projections, d_k = width."""
    def __init__(self, dim):
        super().__init__()
        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)
        self.Wv = nn.Linear(dim, dim, bias=False)
        self.dk = dim

    def forward(self, h):
        a = (self.Wq(h) @ self.Wk(h).transpose(1, 2)) / math.sqrt(self.dk)      # Eq. 2
        alpha = torch.softmax(a.float(), dim=-1).to(h.dtype)                    # Eq. 3 (row-wise)
        o = alpha @ self.Wv(h)                                                 # Eq. 4
        return o, alpha


class PaperDebiaser(nn.Module):
    def __init__(self, patch_size=14, num_classes=2, dim=512):
        super().__init__()
        self.patch_size = patch_size
        self.phi = FeatureExtractor()
        self.attn = Attention(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        P = patchify(x, self.patch_size)                                       # (b, N, c, p, p)
        b, n = P.shape[:2]
        h = self.phi(P.reshape(b * n, *P.shape[2:])).reshape(b, n, -1)         # Eq. 1
        o, alpha = self.attn(h)
        z = o.mean(dim=1)                                                      # Eq. 5
        return self.fc(z), alpha

    @staticmethod
    def patch_scores(alpha):
        """The code's get_top_k score: the N x N attention averaged over query positions -> (b, N)."""
        return alpha.float().mean(dim=1)


class _CodeAttentionBlock(nn.Module):
    """Verbatim structure of the released `networks_bias.AttentionBlock` (pre-LN MHA + MLP, residuals)."""
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=0.0, batch_first=True)
        self.dropout1 = nn.Dropout(0.0)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Dropout(0.0), nn.Linear(hid, dim), nn.Dropout(0.0))

    def forward(self, x):
        r = x
        x = self.norm1(x)
        a, w = self.attn(x, x, x)
        x = r + self.dropout1(a)
        x = x + self.mlp(self.norm2(x))
        return x, w


class CodeDebiaser(nn.Module):
    """The released `networks_bias.BiasLearner` as configured for pnu (num_attn_layers 3, num_heads 4, mlp_ratio 1, learned position
    embedding, final LayerNorm, GAP, class head fc1; the unused bias head fc2 is omitted). Attention returned = the LAST layer's
    weights averaged over heads (nn.MultiheadAttention default), as the code's attn_layer=-1. Only used if A63-P9c C3 = 'code'."""
    def __init__(self, patch_size=14, num_classes=2, dim=512, img_sz=224, layers=3, heads=4, mlp_ratio=1):
        super().__init__()
        self.patch_size = patch_size
        n = (img_sz // patch_size) ** 2
        self.phi = FeatureExtractor()
        self.pos_embedding = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.attention_layers = nn.ModuleList([_CodeAttentionBlock(dim, heads, mlp_ratio) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        P = patchify(x, self.patch_size)
        b, n = P.shape[:2]
        h = self.phi(P.reshape(b * n, *P.shape[2:])).reshape(b, n, -1) + self.pos_embedding[:, :n]
        ws = []
        for layer in self.attention_layers:
            h, w = layer(h)
            ws.append(w)
        z = self.norm(h).mean(dim=1)
        return self.fc(z), ws[-1]
