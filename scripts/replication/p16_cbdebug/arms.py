"""Our arms on CBDebug's OWN test (ISIC trap sets, DISC rule: per split k, train = train CSV, val = 20 % / test = 80 % of the test
CSV; metric test AUROC). Selection only on each split's validation set; each test set scored once per arm.

Lesion ROI = the shared lesion U-Net (/workspace/data/shared/lesion_unet, HAM10000 manual masks, A39 recipe) on the cached
224-px images (upsampled to its 384 input), largest component, outside = mean colour (wtss MEAN_RGB).
Artifact flags = the trap-set CSV columns (7 artifacts), used if every class has >= 3 train images with and without (A41).
  a  mask_cmc on CBDebug's own frozen BioMedCLIP image embeddings of lesion-masked images
  b  DINOv2 ViT-B/14 @ 518 on lesion-masked images + mask_cmc
  c  U-MtE (label-free) on lesion-masked images
  d  EfficientNet-B0 trained on lesion-masked 224-px images (A20 recipe, seed 1234, one per split) + mask_cmc
  erm  DINOv2 unmasked + logistic head;   mask_alone  DINOv2 lesion-masked + logistic head
Heads: class-balanced logistic regression, C in {0.001,0.003,0.01,0.03,0.1,1,10}, mask_cmc mode pooled / per_class, chosen on
validation AUROC (first maximum).

    python scripts/replication/p16_cbdebug/arms.py masks | feats | armd | heads
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication")]
from data import W, load, image_id, ARTS  # noqa: E402

RES = ROOT / "results/replication/cbdebug"
UNET = Path("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt")
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)
SPL = ("train", "val", "test")


def masks():
    import cv2, torch, torch.nn.functional as F
    import segmentation_models_pytorch as smp
    X, pos, sp = load()
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load(UNET, map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    M = np.zeros(X.shape[:3], np.uint8)
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = torch.from_numpy(X[i:i + 64]).cuda().permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=384, mode="bilinear", align_corners=False)
            x = (x - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(net(x)).float()
                p = (p + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
            p = F.interpolate(p, size=224, mode="bilinear", align_corners=False)[:, 0] > 0.5
            for j, m in enumerate(p.cpu().numpy().astype(np.uint8)):
                n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
                if n > 2:
                    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                M[i + j] = m
    empty = int((M.reshape(len(M), -1).sum(1) == 0).sum())
    M[M.reshape(len(M), -1).sum(1) == 0] = 1                                  # empty mask -> whole image
    np.save(W / "masks224.npy", M)
    json.dump({"mean_area": float(M.mean()), "empty_to_whole": empty}, open(RES / "roi_summary.json", "w"), indent=1)
    print("masks", M.shape, "mean area", M.mean(), "empty", empty, flush=True)


def masked(X, M):
    from wtss.utils import MEAN_RGB
    Y = X.copy(); Y[M == 0] = np.asarray(MEAN_RGB, np.uint8); return Y


def feats():
    import torch
    from PIL import Image
    from wtss.umte import UMtE
    from cbdebug import backbone, encode_images
    X, pos, sp = load(); M = np.load(W / "masks224.npy")
    Xm = masked(X, M)
    model, _, mean, std = backbone()
    np.save(W / "a_biomedclip_masked.npy", encode_images(model, Xm, mean, std)); del model; torch.cuda.empty_cache()
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32)
    ims = [Image.fromarray(x) for x in X]
    out = {}
    for view in ("masked", "plain", "insert"):
        F = []
        for k in range(0, len(ims), 128):
            rr = [M[j] for j in range(k, min(k + 128, len(ims)))] if view != "plain" else None
            F.append(um.masked_features(ims[k:k + 128], rr, insert=view == "insert", keys=[f"p16|{j}" for j in range(k, k + 128)]))
        out[view] = np.concatenate(F); print("dino", view, out[view].shape, flush=True)
    np.savez(W / "dino518.npz", **out)


class SplitSetting:
    n_out = 2
    sets = SPL
    train_set, val_sets = "train", ("val",)

    def __init__(self, k):
        X, pos, sp = load(); M = np.load(W / "masks224.npy")
        self.y, self.dir = {}, W / "armd" / f"split{k}"
        self.dir.mkdir(parents=True, exist_ok=True)
        for s in SPL:
            idx = np.array([pos[image_id(i)] for i in sp[k][s]["image"]])
            self.y[s] = sp[k][s]["label"].to_numpy().astype(int)
            p = self.dir / f"masked224_{s}.npy"
            if not p.exists():
                np.save(p, masked(X[idx], M[idx]))

    def dataset(self, k, train):
        import armd_train as A
        return A.CachedNpy(str(self.dir / f"masked224_{k}.npy"), self.y[k])

    def val_metric(self, preds):
        from sklearn.metrics import roc_auc_score
        y, p = preds["val"]; return float(roc_auc_score(y, p[:, 1] - p[:, 0]))

    def labels(self, k):
        return self.y[k], None


def armd(workers=8):
    import armd_train as A
    A.SEED = 1234
    for k in range(1, 6):
        S = SplitSetting(k); out = S.dir / "seed1234"; out.mkdir(exist_ok=True)
        if not (out / "TRAIN_DONE").exists():
            A.train(S, out, workers)
        if not (out / "features.npz").exists():
            A.features(S, out, workers)
        print("armd split", k, json.loads((out / "TRAIN_DONE").read_text()), flush=True)


def _select(Xs, y, A, modes):
    import candidates as CA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    best, sel = None, []
    for mode in modes:
        if mode is None or A.shape[1] == 0:
            Z, mname = Xs, "none"
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["train"], y["train"], A[:, j], mode) for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); Q = q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]
            P = CA.Projector(Q); Z = {s: P(v) for s, v in Xs.items()}; mname = mode
        for C in CS:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(Z["train"], y["train"])
            v = float(roc_auc_score(y["val"], clf.decision_function(Z["val"])))
            sel.append({"mode": mname, "C": C, "val_auroc": v})
            if best is None or v > best[0]:
                best = (v, mname, C, clf.decision_function(Z["test"]))
    v, mname, C, dec = best
    return dec, {"mode": mname, "C": C, "val_auroc": v, "C_edge": "lowest" if C == CS[0] else "highest" if C == CS[-1] else ""}, sel


def heads():
    import candidates as CA
    from sklearn.metrics import roc_auc_score
    from wtss.methods.insertion import fit_difference_subspace
    X, pos, sp = load()
    Ea = np.load(W / "a_biomedclip_masked.npy"); D = np.load(W / "dino518.npz")
    rows, scores, sels = [], [], []
    for k in range(1, 6):
        idx = {s: np.array([pos[image_id(i)] for i in sp[k][s]["image"]]) for s in SPL}
        y = {s: sp[k][s]["label"].to_numpy().astype(int) for s in SPL}
        Araw = (sp[k]["train"][ARTS].to_numpy() > 0.5).astype(int)
        used = [j for j in range(len(ARTS)) if all(((Araw[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in (0, 1))]
        A = Araw[:, used]
        sub = lambda F: {s: F[idx[s]] for s in SPL}
        Xb = sub(D["masked"])
        arms = {"a_biomedclip_mask_cmc": _select(sub(Ea), y, A, CA.CMC_MODES),
                "b_dino518_mask_cmc": _select(Xb, y, A, CA.CMC_MODES),
                "mask_alone_dino518": _select(Xb, y, A[:, :0], (None,)),
                "erm_dino518": _select(sub(D["plain"]), y, A[:, :0], (None,))}
        er = fit_difference_subspace(Xb["train"], D["insert"][idx["train"]], energy=0.90, max_k=64, seed=0)
        arms["c_umte"] = _select({s: er(v) for s, v in Xb.items()}, y, A[:, :0], (None,))
        fd = W / "armd" / f"split{k}" / "seed1234" / "features.npz"
        if fd.exists():
            F = np.load(fd); arms["d_effb0_mask_cmc"] = _select({s: F[s] for s in SPL}, y, A, CA.CMC_MODES)
        for name, (dec, info, sel) in arms.items():
            rows.append({"split": k, "arm": name, "flags_used": ",".join(ARTS[j] for j in used),
                         "test_auroc": float(roc_auc_score(y["test"], dec)), **info})
            sels.append(pd.DataFrame(sel).assign(split=k, arm=name))
            scores.append(pd.DataFrame({"split": k, "method": name, "image": sp[k]["test"]["image"].to_numpy(), "label": y["test"], "score": dec}))
        print(k, {r["arm"]: round(r["test_auroc"], 4) for r in rows if r["split"] == k}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "arms_heads.csv", index=False)
    pd.concat(sels).to_csv(RES / "arms_selection.csv", index=False)
    pd.concat(scores).to_csv(RES / "arms_scores.csv.gz", index=False)
    print(R.groupby("arm").test_auroc.agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    {"masks": masks, "feats": feats, "armd": armd, "heads": heads}[sys.argv[1]]()
