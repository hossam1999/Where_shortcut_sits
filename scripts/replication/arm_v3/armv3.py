"""Arm v3 as a reusable module — the recipe frozen on PanDerm validation data on 2026-12-06 (scripts/replication/p26_panderm,
README round 5), applied unchanged to every paper:
  encoder  PanDerm-Large (frozen; released weights, their LP preprocessing: Resize 256, CenterCrop 224, ImageNet mean/std)
  features [CLS || mean patch token] averaged over the last 4 blocks (final norm), averaged over the 8 dihedral transforms,
           for the original || lesion-masked view (outside the ROI = wtss MEAN_RGB)
  head     class-balanced logistic regression (FastLR, sklearn's objective), features standardised on train;
           mask_cmc mode in {off, pooled, per_class} (artifact flags used if every class has >= 3 train images with and
           without) and C in {0.001 ... 10} chosen on the paper's own validation set by mean(W-F1, BACC, AUROC).
PanDerm's pretraining data (in-house + selected public sets) deliberately excludes the ISIC benchmarks (paper, Discussion)."""
import os, sys, types
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication/p26_panderm")]
import candidates as CA
from fastlr import FastLR
PD = "/workspace/third_party/PanDerm/classification"; CKPT = "/workspace/data/p26_panderm/ckpt/panderm_ll_data6_checkpoint-499.pth"
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)
_enc = None


def _encoder():
    global _enc
    if _enc is None:
        cwd = os.getcwd(); sys.path.insert(0, PD); os.chdir(PD)
        from models.builder import get_encoder
        m, tf = get_encoder(types.SimpleNamespace(pretrained_checkpoint=CKPT), "PanDerm_Large_LP"); os.chdir(cwd)
        _enc = (m.cuda().eval(), tf)
    return _enc


@torch.inference_mode()
def _clsmean4(m, x):
    x = m.patch_embed(x); x = torch.cat((m.cls_token.expand(x.shape[0], -1, -1), x), 1)
    if m.pos_embed is not None: x = x + m.pos_embed.expand(x.shape[0], -1, -1).type_as(x)
    rpb = m.rel_pos_bias() if m.rel_pos_bias is not None else None; hs = []
    for i, blk in enumerate(m.blocks):
        x = blk(x, rel_pos_bias=rpb)
        if i >= len(m.blocks) - 4: hs.append(m.norm(x))
    a = torch.stack(hs).mean(0); return torch.cat([a[:, 0], a[:, 1:].mean(1)], 1)


D4 = [lambda t, k=k, f=f: torch.rot90(t.flip(-1) if f else t, k, (-2, -1)) for f in (0, 1) for k in range(4)]


def mask_image(x, m):
    from wtss.utils import MEAN_RGB
    m = np.asarray(Image.fromarray((np.asarray(m) > 0).astype(np.uint8) * 255).resize((x.shape[1], x.shape[0]), Image.NEAREST)) > 127
    y = x.copy(); y[~m] = np.asarray(MEAN_RGB, np.uint8); return y


def features(images, masks, batch=32):
    """images: N x H x W x 3 uint8 (array or list); masks: N lesion masks (any size, >0 = lesion). Returns N x 4096 float32."""
    m, tf = _encoder(); out = []
    for view in ("plain", "masked"):
        F = []
        for i in range(0, len(images), batch):
            ims = [np.asarray(x) for x in images[i:i + batch]]
            if view == "masked": ims = [mask_image(x, mm) for x, mm in zip(ims, masks[i:i + batch])]
            x = torch.stack([tf(Image.fromarray(im)) for im in ims]).cuda()
            F.append((sum(_clsmean4(m, T(x)) for T in D4) / 8).float().cpu().numpy())
        out.append(np.concatenate(F))
    return np.concatenate(out, 1).astype(np.float32)


def _score(y, P):
    pr = P.argmax(1); K = P.shape[1]
    au = roc_auc_score(y, P[:, 1]) if K == 2 else roc_auc_score(np.eye(K)[y], P, average="weighted")
    return float(np.mean([f1_score(y, pr, average="weighted"), balanced_accuracy_score(y, pr), au]))


def fit(X, y, A=None):
    """X, y: dicts with train / val / test (or any other eval sets); A: train artifact flags (n_train x j, 0/1) or None.
    Returns ({set: probabilities}, choice)."""
    A = np.zeros((len(y["train"]), 0), int) if A is None else np.asarray(A).astype(int)
    K = int(y["train"].max()) + 1
    used = [j for j in range(A.shape[1]) if all(((A[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    best = None
    for cmc in ("off", "pooled", "per_class"):
        if cmc != "off" and not used: continue
        if cmc == "off": Z = X
        else:
            Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], A[:, j], cmc) for j in used], 1)
            q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in X.items()}
        mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: ((v - mu) / sd).astype(np.float32) for s, v in Z.items()}
        for C in CS:
            clf = FastLR(C, wpow=1.0).fit(Z["train"], y["train"]); v = _score(y["val"], clf.predict_proba(Z["val"]))
            if best is None or v > best[0]:
                best = (v, {"cmc": cmc, "C": C, "flags_used": used, "val_score": v}, {s: clf.predict_proba(z) for s, z in Z.items()})
    return best[2], best[1]
