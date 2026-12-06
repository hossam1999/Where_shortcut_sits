"""Thesis arms on PanDerm's own BCN20000 test (README: registered rules). PanDerm features through THEIR encoder / eval transform
(models.builder.get_encoder, Resize 256 + CenterCrop 224, forward_features); lesion masks = shared U-Net on the 224-squashed image,
upsampled to the original size; outside the ROI = wtss MEAN_RGB. DINOv2 @518 via wtss UMtE. Flags = ISIC 2019 artifact masks
(results/replication/isic2019_artifacts/isic2019_artifact_flags.csv).
    python scripts/replication/p26_panderm/arms.py feats | heads"""
import json, os, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/round8")]
PD = Path("/workspace/third_party/PanDerm/classification"); W = Path("/workspace/data/p26_panderm")
IMG = W / "bcn/BCN20000/images"; CSV = W / "bcn/BCN20000/bcn20000.csv"; RES = ROOT / "results/replication/panderm"
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)


def masks(df):
    import cv2, torch.nn.functional as F, segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    M = {}
    for i in range(0, len(df), 64):
        b = df.image.iloc[i:i + 64].tolist()
        x = torch.from_numpy(np.stack([np.asarray(Image.open(IMG / n).convert("RGB").resize((224, 224), Image.BILINEAR)) for n in b])).cuda()
        x = (F.interpolate(x.permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            p = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
        p = (F.interpolate(p, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8)
        for n, m in zip(b, p):
            k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            M[n] = m if m.sum() else np.ones_like(m)
    return M


def apply_mask(im, m):
    from wtss.utils import MEAN_RGB
    a = np.array(im); mm = np.asarray(Image.fromarray(m * 255).resize(im.size, Image.NEAREST)) > 127
    a[~mm] = np.asarray(MEAN_RGB, np.uint8); return Image.fromarray(a)


def feats():
    sys.path.insert(0, str(PD)); os.chdir(PD)
    from models.builder import get_encoder
    df = pd.read_csv(CSV); M = masks(df); np.savez_compressed(W / "masks224.npz", **{n: m for n, m in M.items()})
    args = types.SimpleNamespace(pretrained_checkpoint=str(W / "ckpt/panderm_ll_data6_checkpoint-499.pth"))
    model, tf = get_encoder(args, "PanDerm_Large_LP"); model = model.cuda().eval(); out = {}
    for view in ("plain", "masked"):
        F = []
        for i in range(0, len(df), 64):
            ims = [Image.open(IMG / n).convert("RGB") for n in df.image.iloc[i:i + 64]]
            if view == "masked": ims = [apply_mask(im, M[n]) for im, n in zip(ims, df.image.iloc[i:i + 64])]
            with torch.inference_mode():
                F.append(model.forward_features(torch.stack([tf(im) for im in ims]).cuda(), is_train=False).float().cpu().numpy())
        out[f"panderm_{view}"] = np.concatenate(F); print("panderm", view, out[f"panderm_{view}"].shape, flush=True)
    del model; torch.cuda.empty_cache()
    from wtss.umte import UMtE
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32); F = []
    for i in range(0, len(df), 128):
        b = df.image.iloc[i:i + 128].tolist()
        F.append(um.masked_features([Image.open(IMG / n).convert("RGB").resize((224, 224), Image.BILINEAR) for n in b], [M[n] for n in b]))
    out["dino_masked"] = np.concatenate(F); np.savez(W / "feats.npz", **out); print("FEATS_DONE", flush=True)


def heads():
    import candidates as CA
    sys.path.insert(0, str(Path(__file__).resolve().parent)); from fastlr import FastLR
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    df = pd.read_csv(CSV); Fz = np.load(W / "feats.npz")
    fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
    flags = ["mvig_in_roi", "mvig_any", "inkmark_in_roi"]
    A_all = fl.reindex(df.isic_id)[flags].fillna(False).astype(int).to_numpy()
    idx = {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}; y = {s: df.label.to_numpy()[idx[s]] for s in idx}
    At = A_all[idx["train"]]; K = 9
    used = [j for j in range(len(flags)) if all(((At[:, j] == v) & (y["train"] == c)).sum() >= 3 for v in (0, 1) for c in range(K))]
    print("flags used", [flags[j] for j in used], flush=True)

    def select(X, modes, A):
        best = None
        for mode in modes:
            if mode is None or A.shape[1] == 0: Z, mn = X, "none"
            else:
                Q = np.concatenate([CA.cmc_directions(X["train"], y["train"], A[:, j], mode) for j in range(A.shape[1])], 1)
                q, rr = np.linalg.qr(Q); P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in X.items()}; mn = mode
            mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6; Z = {s: (v - mu) / sd for s, v in Z.items()}
            for C in CS:
                clf = FastLR(C).fit(Z["train"], y["train"])  # same objective as sklearn LogisticRegression(class_weight="balanced"), GPU L-BFGS
                v = balanced_accuracy_score(y["val"], clf.predict(Z["val"]))
                if best is None or v > best[0]: best = (v, mn, C, clf.predict_proba(Z["test"]))
        return best
    sub = lambda F: {s: F[idx[s]] for s in idx}; A = At[:, used]
    arms = {"a_panderm_masked_cmc": select(sub(Fz["panderm_masked"]), ("pooled", "per_class"), A),
            "panderm_masked": select(sub(Fz["panderm_masked"]), (None,), A[:, :0]),
            "erm_panderm_ourhead": select(sub(Fz["panderm_plain"]), (None,), A[:, :0]),
            "b_dino518_masked_cmc": select(sub(Fz["dino_masked"]), ("pooled", "per_class"), A)}
    te = df.iloc[idx["test"]].reset_index(drop=True)
    rows = []
    for name, (v, mode, C, P) in arms.items():
        np.save(RES / f"probs_{name}.npy", P); rows.append({"arm": name, "mode": mode, "C": C, "val_bacc": v}); print(name, mode, C, round(v, 4), flush=True)
    pd.DataFrame(rows).to_csv(RES / "arms_selection.csv", index=False); te[["image", "isic_id", "label"]].to_csv(RES / "test_index.csv", index=False)
    print("HEADS_DONE", flush=True)


if __name__ == "__main__":
    {"feats": feats, "heads": heads}[sys.argv[1]]()
