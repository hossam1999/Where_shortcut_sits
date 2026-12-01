"""P11 (Kina & Petersen, A62): lung ROIs (A51 recipe) and our arms on their CheXpert drain-shortcut benchmark.

Data = exactly their splits (`csv_data/` @ f88bddb): fit = train_drain_shortcut.csv (2,307), val = val_drain_shortcut.csv (577),
test_aligned / test_misaligned = their test rule (dataset.py:192-218; 50 + 50, pure). Label = Pneumothorax, group flag = Drain.
Images: CheXpert-v1.0-small JPEGs (grey), as RGB.
Lung ROI (A51/A62): TorchXRayVision PSPNet (chestx_det) at 512 x 512 (the image squashed to 512, as P1/P9), left ∪ right, p > 0.5.
  PRIMARY = fixed population template: mean mask over fit images with Pneumothorax = 0 and Drain = 0, > 0.5, dilated by 3 % of the
  side (round(0.03 x 512) = 15 px, elliptical); the same region for every image. SECONDARY ("secondary, no verdict") = each image's
  own mask, empty -> whole image. The 512-px mask is resized (nearest) to the image's own size; outside = MEAN_RGB.
Arms (selection for every head = their fairness score on the validation split = harmonic mean of the two cross-group AUROCs,
`scoring.compute_group_fairness_score`, power -1; their own criterion; mask_cmc mode and C chosen on it, first maximum):
  a  mask_cmc on the frozen MedImageInsight features (their encoder and transform) of ROI-masked images; C {0.01, 0.1, 1, 10}
  b  DINOv2 ViT-B/14 @ 518 on ROI-masked images (wtss.umte) + mask_cmc; C {0.01, 0.1, 1, 10}
  c  U-MtE (label-free difference subspace of the insertion view of the fit images); C {0.01, 0.1, 1, 10}; reported only (A62)
  d  EfficientNet-B0 trained on ROI-masked images (A20 recipe via armd_train: Adam 1e-4, batch 64, <= 50 epochs, patience 5 on the
     validation fairness score; 480 px = the resolution MedImageInsight sees; their augmentation for foundation backbones = none),
     10 training seeds (42-51), + mask_cmc on the A21 grid
  erm_dino518  DINOv2 on unmasked images + plain logistic head;  mask_alone_dino518  DINOv2 on ROI-masked images + plain head
Heads a, b, c, erm, mask_alone are deterministic (fixed features, liblinear); their one fit is paired with every competitor run.

Stages (each skips finished work):
  rois        (ours, GPU)        PSPNet masks + template + summary
  features_a  (their env, GPU)   MedImageInsight features of masked images     /workspace/envs/kina/bin/python ... features_a
  features_bc (ours, GPU)        DINOv2 masked / plain / insertion features
  armd        (ours, GPU)        EfficientNet-B0, seeds 42-51
  heads       (ours, CPU)        per-image test scores of every arm -> results/replication/kina/arms_scores_<roi>.csv.gz
    python scripts/replication/p11_arms.py <stage> [--roi template|perimage]
"""
import argparse, json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLONE = Path("/workspace/third_party/kina_calibration_upstream"); CSV = CLONE / "csv_data"
CX = Path("/workspace/data/chexpert")
W = Path("/workspace/data/p11_arms"); W.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/replication/kina"; RES.mkdir(parents=True, exist_ok=True)
SPLITS = ("fit", "val", "test_aligned", "test_misaligned")
CS = (0.01, 0.1, 1.0, 10.0)
SEEDS_D = tuple(range(42, 52))
MEAN_RGB = (124, 116, 104)
ROI = "template"


def sfx():
    return "" if ROI == "template" else "_pi"


def table():
    """{split: DataFrame(Path, y, g)} in the order of their datasets."""
    t = {"fit": pd.read_csv(CSV / "train_drain_shortcut.csv"), "val": pd.read_csv(CSV / "val_drain_shortcut.csv")}
    a, m = pd.read_csv(CSV / "test_drain_shortcut_aligned.csv"), pd.read_csv(CSV / "test_drain_shortcut_misaligned.csv")
    tot = pd.concat([a, m], ignore_index=True).drop_duplicates(subset=["Path"]); d = pd.to_numeric(tot.Drain, errors="coerce")
    t["test_aligned"] = tot[tot.Pneumothorax == d]; t["test_misaligned"] = tot[(tot.Pneumothorax != d) & ~d.isna()]
    out = {}
    for k, df in t.items():
        p = df.Path.str.replace("CheXpert-v1.0/", "CheXpert-v1.0-small/", regex=False).reset_index(drop=True)
        out[k] = pd.DataFrame({"Path": p, "y": df.Pneumothorax.astype(int).to_numpy(), "g": pd.to_numeric(df.Drain).to_numpy()})
    assert len(out["test_aligned"]) == len(out["test_misaligned"]) == 50
    assert not out["fit"].g.isna().any() and not out["val"].g.isna().any()
    return out


def rgb(path):
    with Image.open(CX / path) as im:
        return im.convert("RGB")


def roi_for(path, z):
    """512-px ROI of one image (template or its own mask; empty own mask -> whole image)."""
    if ROI == "template":
        return np.load(W / "lung_template512.npz")["template"].astype(bool)
    u = z[path].astype(bool)
    return u if u.any() else np.ones_like(u)


def masked(path, z, size=None):
    im = rgb(path); r = roi_for(path, z)
    r = np.asarray(Image.fromarray(r.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 0
    a = np.asarray(im).copy(); a[~r] = np.asarray(MEAN_RGB, np.uint8); im = Image.fromarray(a)
    return im.resize((size, size), Image.BICUBIC) if size else im


def masks_dict():
    z = np.load(W / "lung_masks512.npz")
    return dict(zip(z["paths"].tolist(), z["masks"]))


def masks_z():
    return masks_dict() if ROI != "template" else None


def fairness(y, s, g):
    """their compute_group_fairness_score (power -1) for one binary group: harmonic mean of AUROC(pos g1 vs neg g0) and
    AUROC(pos g0 vs neg g1) = on the test sets, the aligned and the misaligned AUROC."""
    from sklearn.metrics import roc_auc_score
    y, s, g = np.asarray(y), np.asarray(s, float), np.asarray(g)
    a = []
    for gp, gn in ((1, 0), (0, 1)):
        m = ((y == 1) & (g == gp)) | ((y == 0) & (g == gn))
        a.append(roc_auc_score(y[m], s[m]))
    return 2 / (1 / a[0] + 1 / a[1]), a


# ------------------------------------------------------------------------------------------------------------- ROIs
def rois():
    import cv2, torch
    import torchxrayvision as xrv
    T = table(); paths = sorted({p for df in T.values() for p in df.Path})
    f = W / "lung_masks512.npz"
    if not f.exists():
        m = xrv.baseline_models.chestx_det.PSPNet().eval().cuda()
        li, ri = m.targets.index("Left Lung"), m.targets.index("Right Lung"); out = {}
        with torch.inference_mode():
            for k in range(0, len(paths), 32):
                ps = paths[k:k + 32]
                g = np.stack([cv2.resize(np.asarray(Image.open(CX / p).convert("L")), (512, 512), interpolation=cv2.INTER_LINEAR) for p in ps])
                x = torch.from_numpy(g.astype(np.float32) / 255 * 2048 - 1024)[:, None].cuda()
                p = torch.sigmoid(m(x))
                for j, q in enumerate(ps):
                    out[q] = ((p[j, li] > 0.5) | (p[j, ri] > 0.5)).cpu().numpy().astype(np.uint8)
                print(k, flush=True)
        np.savez_compressed(f, paths=np.array(list(out)), masks=np.stack(list(out.values())))
    z = masks_dict(); fit = T["fit"]
    sel = fit[(fit.y == 0) & (fit.g == 0)].Path
    mean = np.mean([z[p].astype(np.float64) for p in sel], 0); core = (mean > 0.5).astype(np.uint8)
    r = int(round(0.03 * 512)); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); tmpl = cv2.dilate(core, k)
    np.savez(W / "lung_template512.npz", template=tmpl, core=core, mean=mean.astype(np.float32))
    img = cv2.cvtColor((mean * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for mm, col in ((tmpl, (0, 0, 255)), (core, (0, 255, 255))):
        cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, 1)
    cv2.imwrite(str(W / "lung_template.png"), img)   # local only (A62: not committed)
    cells = {}
    for s, df in T.items():
        for (yy, gg), q in df.groupby(["y", "g"]):
            a = np.array([z[p].mean() for p in q.Path]); e = int(sum(z[p].sum() == 0 for p in q.Path))
            cells[f"{s}|Pneumothorax={yy}|Drain={int(gg)}"] = {"n": int(len(q)), "mean_mask_area_fraction": float(a.mean()), "empty_masks": e}
    summ = {"n_images": len(paths), "template_from": "fit, Pneumothorax = 0 and Drain = 0", "n_template_images": int(len(sel)),
            "threshold": 0.5, "dilation_px_at_512": r, "core_area_fraction": float(core.mean()), "template_area_fraction": float(tmpl.mean()),
            "per_cell_own_mask": cells}
    (RES / "lung_template_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------------------------------------ arm a (their env)
def features_a():
    import torch
    os.environ.setdefault("MEDIMAGEINSIGHT_REPO", "/workspace/models/MedImageInsights")
    sys.path.insert(0, str(CLONE)); os.chdir(CLONE)
    from model import _build_encoder
    from dataset import MedImageInsightTransform
    f = W / f"mii_masked{sfx()}.npz"
    if f.exists():
        return
    enc, _ = _build_encoder("medimageinsight"); enc = enc.cuda().eval(); tf = MedImageInsightTransform(os.environ["MEDIMAGEINSIGHT_REPO"], augment=False)
    T = table(); z = masks_z(); out = {}
    with torch.no_grad():
        for s, df in T.items():
            X = []
            for k in range(0, len(df), 32):
                x = torch.stack([tf(masked(p, z)) for p in df.Path[k:k + 32]]).cuda(); X.append(enc(x).float().cpu().numpy())
            out[s] = np.concatenate(X); print("a", s, out[s].shape, flush=True)
    np.savez(f, **out)


# ------------------------------------------------------------------------------------------------- arms b, c (ours)
def features_bc():
    from wtss.umte import UMtE
    f = W / f"dino518{sfx()}.npz"
    if f.exists():
        return
    T = table(); z = masks_z(); um = UMtE("dino518", device="cuda", seed=0, batch_size=16); out = {}
    for s, df in T.items():
        ims = [rgb(p) for p in df.Path]; rr = [roi_for(p, z) for p in df.Path]
        out[f"masked_{s}"] = np.concatenate([um.masked_features(ims[k:k + 128], rr[k:k + 128]) for k in range(0, len(ims), 128)])
        if ROI == "template":
            out[f"plain_{s}"] = np.concatenate([um.masked_features(ims[k:k + 128], None) for k in range(0, len(ims), 128)])
        if s == "fit":
            keys = [f"p11|fit|{p}" for p in df.Path]
            out["insert_fit"] = np.concatenate([um.masked_features(ims[k:k + 128], rr[k:k + 128], insert=True, keys=keys[k:k + 128])
                                                for k in range(0, len(ims), 128)])
        print("bc", s, out[f"masked_{s}"].shape, flush=True)
    np.savez(f, **out)


# ------------------------------------------------------------------------------------------------------ arm d (ours)
class P11Setting:
    n_out = 2
    sets = SPLITS
    train_set, val_sets = "fit", ("val",)

    def __init__(self):
        self.T = table(); self.dir = W / f"armd{sfx()}"; self.dir.mkdir(parents=True, exist_ok=True); z = masks_z()
        for s, df in self.T.items():
            p = self.dir / f"masked480_{s}.npy"
            if not p.exists():
                np.save(p, np.stack([np.asarray(masked(q, z, 480)) for q in df.Path]))

    def dataset(self, k, train):
        import armd_train as A
        return A.CachedNpy(str(self.dir / f"masked480_{k}.npy"), self.T[k].y.to_numpy())   # no augmentation (their foundation path)

    def val_metric(self, preds):
        y, p = preds["val"]; return float(fairness(y, p[:, 1] - p[:, 0], self.T["val"].g.to_numpy()[:len(y)])[0])

    def labels(self, k):
        return self.T[k].y.to_numpy(), self.T[k].g.to_numpy()[:, None].astype(int)


def armd(workers):
    import armd_train as A
    S = P11Setting()
    for s in SEEDS_D:
        out = S.dir / f"seed{s}"; out.mkdir(exist_ok=True); A.SEED = s
        if not (out / "TRAIN_DONE").exists():
            A.train(S, out, workers)
        if not (out / "features.npz").exists():
            A.features(S, out, workers)
        print("armd seed", s, json.loads((out / "TRAIN_DONE").read_text()), flush=True)


# ------------------------------------------------------------------------------------------------------ heads (ours)
def used_flags(y, A):
    keep = []
    for j in range(A.shape[1]):
        ct = pd.crosstab(A[:, j], y).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        if (ct >= 3).all().all():
            keep.append(j)
    return keep


def _select(Xs, T, A, modes, grid):
    import candidates as CA
    from sklearn.linear_model import LogisticRegression
    yf, yv, gv = T["fit"].y.to_numpy(), T["val"].y.to_numpy(), T["val"].g.to_numpy()
    best, sel = None, []
    for mode in modes:
        if mode is None or A.shape[1] == 0:
            Z, mode = Xs, None
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["fit"], yf, A[:, j], mode) for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); Q = q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]
            P = CA.Projector(Q); Z = {s: P(v) for s, v in Xs.items()}
        for C in grid:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(Z["fit"], yf)
            v = float(fairness(yv, clf.decision_function(Z["val"]), gv)[0])
            sel.append({"mode": mode or "none", "C": C, "val_fairness": v})
            if best is None or v > best[1]:
                best = (clf, v, mode or "none", C, Z)
    clf, v, mode, C, Z = best
    return ({s: clf.decision_function(Z[s]) for s in ("test_aligned", "test_misaligned")},
            {"mode": mode, "C": C, "val_fairness": v, "C_edge": "lowest" if C == grid[0] else "highest" if C == grid[-1] else ""}, sel)


def heads():
    import candidates as CA
    import armd_train as A
    from sklearn.metrics import roc_auc_score
    from wtss.methods.insertion import fit_difference_subspace
    T = table(); Af = T["fit"].g.to_numpy()[:, None].astype(int); used = used_flags(T["fit"].y.to_numpy(), Af); Afl = Af[:, used]
    arms = {}
    fa = W / f"mii_masked{sfx()}.npz"
    if fa.exists():
        z = np.load(fa); arms["a_mii_mask_cmc"] = {"all": _select({s: z[s] for s in SPLITS}, T, Afl, CA.CMC_MODES, CS)}
    z = np.load(W / f"dino518{sfx()}.npz"); Xb = {s: z[f"masked_{s}"] for s in SPLITS}
    arms["b_dino518_mask_cmc"] = {"all": _select(Xb, T, Afl, CA.CMC_MODES, CS)}
    er = fit_difference_subspace(Xb["fit"], z["insert_fit"], energy=0.90, max_k=64, seed=0)
    arms["c_umte"] = {"all": _select({s: er(v) for s, v in Xb.items()}, T, Afl[:, :0], (None,), CS)}
    arms["mask_alone_dino518"] = {"all": _select(Xb, T, Afl[:, :0], (None,), CS)}
    if ROI == "template":
        arms["erm_dino518"] = {"all": _select({s: z[f"plain_{s}"] for s in SPLITS}, T, Afl[:, :0], (None,), CS)}
    dd = W / f"armd{sfx()}"
    per = {}
    for s in SEEDS_D:
        f = dd / f"seed{s}" / "features.npz"
        if f.exists():
            F = np.load(f); per[s] = _select({k: F[k] for k in SPLITS}, T, Afl, CA.CMC_MODES, A.CS)
    if per:
        arms["d_effb0_mask_cmc"] = per
    rows, scores, sels = [], [], []
    for name, d in arms.items():
        for seed, (sc, info, sel) in d.items():
            fs, (al, mi) = fairness(np.r_[T["test_aligned"].y, T["test_misaligned"].y], np.r_[sc["test_aligned"], sc["test_misaligned"]],
                                    np.r_[T["test_aligned"].g, T["test_misaligned"].g])
            rows.append({"roi": ROI, "arm": name, "seed": seed, "flags": ",".join("Drain" for _ in used),
                         "aligned_auroc": float(roc_auc_score(T["test_aligned"].y, sc["test_aligned"])),
                         "misaligned_auroc": float(roc_auc_score(T["test_misaligned"].y, sc["test_misaligned"])),
                         "fairness_score": float(fs), **info})
            assert abs(rows[-1]["aligned_auroc"] - al) < 1e-9 and abs(rows[-1]["misaligned_auroc"] - mi) < 1e-9
            sels.append(pd.DataFrame(sel).assign(roi=ROI, arm=name, seed=seed))
            for ts in ("test_aligned", "test_misaligned"):
                scores.append(pd.DataFrame({"roi": ROI, "method": name, "seed": seed, "test_set": ts.split("_")[1], "Path": T[ts].Path,
                                            "label": T[ts].y, "drain": T[ts].g, "score": sc[ts]}))
    pd.DataFrame(rows).to_csv(RES / f"arms_heads{sfx()}.csv", index=False, float_format="%.6f")
    pd.concat(scores).to_csv(RES / f"arms_scores{sfx()}.csv.gz", index=False, float_format="%.6f")
    pd.concat(sels).to_csv(RES / f"arms_selection{sfx()}.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(rows)[["arm", "seed", "aligned_auroc", "misaligned_auroc", "fairness_score", "mode", "C", "val_fairness"]].to_string())


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "round8"), str(ROOT / "scripts" / "replication")]
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--roi", default="template", choices=("template", "perimage"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(); ROI = a.roi
    {"rois": rois, "features_a": features_a, "features_bc": features_bc, "armd": lambda: armd(a.workers), "heads": heads}[a.stage]()
