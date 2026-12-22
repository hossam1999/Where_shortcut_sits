"""A75 (docs/extensions/cpt_20261222/PROTOCOL.md): our own implementation of CPT, written from the paper and the protocol only.
Prompted ViT-B/16, group gradients, the two weight steps, the sampler, data access.  No test image can be reached through this module."""
import hashlib, os
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[4]; DOC = ROOT / "docs/extensions/cpt_20261222"; RES = ROOT / "results/extensions/cpt_20261222"; BRANCH = "claude/festive-bohr-95evo5"
PRIV = Path(os.environ.get("CPT_PRIV", "/workspace/data/cpt")); NPZ = PRIV / "ViT-B_16.npz"; NPZ_BYTES, NPZ_MD5 = 412815506, "2XFdO/OegHM3o8PhF3VnOA=="
K, L_PROMPT, WIDTH, DEPTH, HEADS, N_TRAINABLE = 4, 5, 768, 12, 12, 47618
CFG = {"lr": 0.003, "momentum": 0.9, "weight_decay": 0.01, "batch": 16, "epochs": 100, "clip": 1.0, "prompt_dropout": 0.1, "eval_every": 30, "sampler_power": 1.5, "early_epochs": 50, "short_side": 512}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225); SPLITS, SEEDS = (1, 2, 3, 4, 5), (0, 1, 2); EPS = 1e-4


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ model
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6); self.q = nn.Linear(WIDTH, WIDTH); self.k = nn.Linear(WIDTH, WIDTH); self.v = nn.Linear(WIDTH, WIDTH); self.out = nn.Linear(WIDTH, WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6); self.fc1 = nn.Linear(WIDTH, 4 * WIDTH); self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        B, N, _ = x.shape; h = self.norm1(x); s = lambda t: t.view(B, N, HEADS, WIDTH // HEADS).transpose(1, 2)
        a = Fn.scaled_dot_product_attention(s(self.q(h)), s(self.k(h)), s(self.v(h))).transpose(1, 2).reshape(B, N, WIDTH)
        x = x + self.out(a); return x + self.fc2(Fn.gelu(self.fc1(self.norm2(x))))


class PromptedViT(nn.Module):
    """Frozen ViT-B/16; 5 learnable prompts between the class token and the patches at the input of every layer, replacing the previous layer's; linear classifier on the final class token."""
    def __init__(self, seed=0):
        super().__init__(); self.patch = nn.Conv2d(3, WIDTH, 16, 16); self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH)); self.pos = nn.Parameter(torch.zeros(1, 197, WIDTH))
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH)); self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        for p in self.parameters(): p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed); r = float(np.sqrt(6.0 / (3 * 16 * 16 + WIDTH)))
        self.prompts = nn.Parameter(torch.rand(DEPTH, L_PROMPT, WIDTH, generator=g) * 2 * r - r)
        self.weight = nn.Parameter(torch.randn(2, WIDTH, generator=g) * float(np.sqrt(2.0 / 2)))          # Kaiming normal, fan-out = 2 classes, gain sqrt(2)
        self.bias = nn.Parameter(torch.zeros(2))                                                            # equal constants: the softmax does not depend on their value

    def trainable(self): return [self.prompts, self.weight, self.bias]

    def forward(self, x, drop=None, per_sample=None):
        """drop: (keep mask / keep prob) of shape (B, 12, 5, 768) or None.  per_sample: per-image copies of the trainable tensors (for group gradients)."""
        B = len(x); P, W, b = per_sample if per_sample is not None else [t.unsqueeze(0).expand(B, *t.shape) for t in self.trainable()]
        if drop is not None: P = P * drop
        t = torch.cat([self.cls.expand(B, -1, -1), self.patch(x).flatten(2).transpose(1, 2)], 1) + self.pos
        for i, blk in enumerate(self.blocks): t = blk(torch.cat([t[:, :1], P[:, i], t[:, 1 if i == 0 else 1 + L_PROMPT:]], 1))
        return torch.einsum("bcd,bd->bc", W, self.norm(t)[:, 0]) + b


def load_backbone(model, path=NPZ, check=True):
    """ImageNet-21k ViT-B/16 (224 px, patch 16) from the original .npz; the 21k head and pre-logits layer are not used."""
    if check:
        import base64
        h = hashlib.md5(Path(path).read_bytes()); assert Path(path).stat().st_size == NPZ_BYTES and base64.b64encode(h.digest()).decode() == NPZ_MD5, "wrong backbone file"
    z = np.load(path); T = lambda k: torch.from_numpy(np.array(z[k])); used = set()
    def put(p, k, f=lambda t: t): t = f(T(k)); assert t.shape == p.shape, (k, t.shape, p.shape); p.data.copy_(t); used.add(k)
    put(model.patch.weight, "embedding/kernel", lambda t: t.permute(3, 2, 0, 1)); put(model.patch.bias, "embedding/bias"); put(model.cls, "cls"); put(model.pos, "Transformer/posembed_input/pos_embedding")
    put(model.norm.weight, "Transformer/encoder_norm/scale"); put(model.norm.bias, "Transformer/encoder_norm/bias")
    for i, b in enumerate(model.blocks):
        e = f"Transformer/encoderblock_{i}/"; a = e + "MultiHeadDotProductAttention_1/"
        for ln, n in ((b.norm1, "LayerNorm_0"), (b.norm2, "LayerNorm_2")): put(ln.weight, e + n + "/scale"); put(ln.bias, e + n + "/bias")
        for m, n in ((b.q, "query"), (b.k, "key"), (b.v, "value")): put(m.weight, a + n + "/kernel", lambda t: t.reshape(WIDTH, WIDTH).T); put(m.bias, a + n + "/bias", lambda t: t.reshape(WIDTH))
        put(b.out.weight, a + "out/kernel", lambda t: t.reshape(WIDTH, WIDTH).T); put(b.out.bias, a + "out/bias")
        for m, n in ((b.fc1, "Dense_0"), (b.fc2, "Dense_1")): put(m.weight, e + "MlpBlock_3/" + n + "/kernel", lambda t: t.T); put(m.bias, e + "MlpBlock_3/" + n + "/bias")
    assert set(z.files) - used == {"head/kernel", "head/bias", "pre_logits/kernel", "pre_logits/bias"}, "unused backbone arrays"
    return model


def check_model(m):
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == N_TRAINABLE and {id(p) for p in m.parameters() if p.requires_grad} == {id(p) for p in m.trainable()}
    assert m.patch.kernel_size == (16, 16) and m.pos.shape[1] == 1 + (224 // 16) ** 2


# ------------------------------------------------------------------ group gradients and the weight step
def group_grads(model, x, y, g, drop=None):
    """Mean loss and gradient of every group present, from ONE backward pass: groups are disjoint images, so per-image copies of the trainable tensors separate them exactly.
    Returns losses (K,) with NaN for missing groups, gradient matrix (K, 47618) with zeros for missing groups, logits."""
    B = len(x); leaf = [t.detach().unsqueeze(0).expand(B, *t.shape).clone().requires_grad_(True) for t in model.trainable()]
    z = model(x, drop, leaf); ce = Fn.cross_entropy(z.float(), y, reduction="none"); H = Fn.one_hot(g, K).to(ce.dtype); n = H.sum(0); H = H / n.clamp(min=1)          # columns: 1 / n_k for members
    G = torch.autograd.grad((ce * H.sum(1)).sum(), leaf); M = (H > 0).to(ce.dtype); flat = torch.cat([q.reshape(B, -1) for q in G], 1).to(ce.dtype)
    l = (ce.detach() * H.T).sum(1); l = torch.where(n > 0, l, torch.full_like(l, float("nan"))); return l, M.T @ flat, z.detach()


def _lp(obj, G, lower, extra=None):
    """max obj.w over the simplex with (Gw)_k >= lower_k (None = no constraint) and optional extra (row, bound).  None if there is no solution."""
    from scipy.optimize import linprog
    A = [-G[k] for k in range(len(G)) if lower[k] is not None]; b = [-lower[k] for k in range(len(G)) if lower[k] is not None]
    if extra is not None: A.append(-extra[0]); b.append(-extra[1])
    s = np.abs(obj).max(); r = linprog(-obj / s if s > 0 else -obj, A_ub=np.array(A) if A else None, b_ub=np.array(b) if b else None, A_eq=np.ones((1, len(G))), b_eq=[1.0], bounds=[(0, 1)] * len(G), method="highs")
    if r.status != 0 or r.x is None: return None
    w = np.clip(r.x, 0, None); return w / w.sum()


def weight_step(variant, l, G):
    """l (K,) mean group losses (NaN = group missing), G (K, K) = g_i.g_j.  Returns (w on the simplex, event) with event in lp / balanced / missing / no_solution."""
    l = np.asarray(l, float); G = np.asarray(G, float); have = np.flatnonzero(np.isfinite(l)); w = np.zeros(K); uni = np.full(K, 1.0 / K)
    if variant == "P":                                             # paper, equations 4-7; a missing group is left out of the programme and gets 0
        q = l[have]; g = G[np.ix_(have, have)]; n = len(have); e = np.exp(q - q.max()); p = e / e.sum(); lp = np.log(np.clip(p, 1e-300, None)); a = p * lp - p * (p * lp).sum()
        if np.sqrt(max(a @ g @ a, 0.0)) <= EPS: w[have] = 1.0 / n; return w, "balanced"
        s = np.diag(g).max(); g = g / s; ga = g @ a; low = [float(v) for v in ga]; low[int(q.argmax())] = 0.0; x = _lp(ga, g, low)      # scaling G by a constant changes no constraint
        if x is None: w[have] = 1.0 / n; return w, "no_solution"
        w[have] = x; return w, "lp"
    if variant != "C": raise ValueError(variant)
    if len(have) < K: return uni, "missing"
    q = np.clip(l, 1e-300, None); q = q / q.sum(); lk = np.log(K * np.clip(q, 1e-300, None)); u = float((q * lk).sum()); a = lk - u; s = np.diag(G).max()
    if s <= 0: return uni, "no_solution"
    g = G / s; ga = g @ a
    if u > EPS:
        if (ga > 0).any(): low = [float(v) if v <= 0 else None for v in ga]; low[int(l.argmax())] = 0.0
        else: low = [0.0] * K
        x = _lp(ga, g, low); return (uni, "no_solution") if x is None else (x, "lp")
    x = _lp(g.sum(0), g, [0.0] * K, extra=(ga, min(0.0, float(ga.max())))); return (uni, "no_solution") if x is None else (x, "balanced")


def assign(model, flat):
    i = 0
    for p in model.trainable(): p.grad = flat[i:i + p.numel()].view_as(p).to(p.dtype).clone(); i += p.numel()
    assert i == len(flat) == N_TRAINABLE


# ------------------------------------------------------------------ data
def group_of(label, hair): return 2 * np.asarray(label).astype(int) + np.asarray(hair).astype(int)      # benign 0/1, malignant 2/3 without / with hair


def sampler_indices(g, seed, epoch, power=CFG["sampler_power"]):
    """One epoch: n draws with replacement, weight (N / n_group)^1.5."""
    g = np.asarray(g); n = np.bincount(g, minlength=K); w = (len(g) / np.maximum(n, 1)) ** power; p = w[g] / w[g].sum(); return np.random.default_rng([7501, seed, epoch]).choice(len(g), len(g), p=p)


class TrainingData:
    """Train and validation rows of one split.  Reads only trainval/split<k>_{train,val}.csv; asking for any other image is an error."""
    def __init__(self, split, root=None):
        r = Path(root or PRIV); self.dir = r / "images"; self.tr, self.va = (pd.read_csv(r / f"trainval/split{split}_{s}.csv", dtype={"image": str}) for s in ("train", "val"))
        self.allowed = set(self.tr.image) | set(self.va.image); self.g = group_of(self.tr.label, self.tr.hair); self._c = {}

    def image(self, i):
        from PIL import Image
        if i not in self.allowed: raise PermissionError(f"{i} is not a training or validation image of this split")
        if i not in self._c: self._c[i] = np.asarray(Image.open(self.dir / f"{i}.png").convert("RGB"))
        return Image.fromarray(self._c[i])

    def preload(self, threads=4):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as ex: list(ex.map(self.image, sorted(self.allowed)))
        return self


def eval_tensor(im, hue=None):
    """Resize to 224 x 224, ImageNet normalisation.  hue: factor for the reported jitter variant of the scoring."""
    from torchvision.transforms import functional as T
    im = T.resize(im, [224, 224], antialias=True)
    if hue is not None: im = T.adjust_hue(im, hue)
    return T.normalize(T.to_tensor(im), MEAN, STD)


def train_tensor(im, rng_seed):
    """Flips, RandomResizedCrop 224 (scale 0.75-1), rotation up to 45 degrees, hue jitter 0.2.  One private random stream per draw, so workers and resuming do not change it."""
    from torchvision import transforms as V; from torchvision.transforms import functional as T
    s = np.random.SeedSequence(rng_seed).generate_state(1, np.uint64)[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(s) % (2 ** 63))
        if torch.rand(1) < 0.5: im = T.hflip(im)
        if torch.rand(1) < 0.5: im = T.vflip(im)
        im = T.resized_crop(im, *V.RandomResizedCrop.get_params(im, (0.75, 1.0), (3 / 4, 4 / 3)), [224, 224], antialias=True)
        im = T.rotate(im, float(torch.empty(1).uniform_(-45, 45))); im = T.adjust_hue(im, float(torch.empty(1).uniform_(-0.2, 0.2)))
    return T.normalize(T.to_tensor(im), MEAN, STD)


class EpochDraws(torch.utils.data.Dataset):
    def __init__(self, data, seed, epoch): self.d, self.key, self.ix = data, (7502, seed, epoch), sampler_indices(data.g, seed, epoch)
    def __len__(self): return len(self.ix)
    def __getitem__(self, j): r = self.d.tr.iloc[int(self.ix[j])]; return train_tensor(self.d.image(r.image), (*self.key, j)), int(r.label), int(self.d.g[self.ix[j]])
