"""P9 (SilverLining, A47 / A49): our arms on their PneumoniaMNIST benchmark (pnu_spatial, pnu_spectral, pnu_both) and on the
location variant (pnu_spatial_loc: the same letters drawn at the lung centroids).

Data = exactly the images their dataset class renders (`dataloaders/pnu_dataset.py` of the clone with `location_variant.patch`,
which leaves the three original settings unchanged): fit = their training split (95 % shortcut), val = their validation split
(50 % same-class shortcut, 50 % clean), test_counter = their counter test (50 % opposite-class shortcut, 50 % clean), 224 px RGB.
Lung ROI: PSPNet lungs (`p9_lung_rois.py`); empty mask -> whole image (STATUS 2026-11-29 ~17:50, item 3). Outside = MEAN_RGB.
Flags (training only, A47): marker = bias label 1 or 3, brightness = 2 or 3; a flag is used if it has >= 3 fit images in each
flag x class group (A13 rule). Selection for every head (A49): AUROC on the clean (bias 0) validation images.
  b  DINOv2 ViT-B/14 @ 518 on lung-masked images (wtss.umte masked view) + mask_cmc; C {0.01, 0.1, 1, 10}
  c  U-MtE (label-free difference subspace of the insertion view of the fit images); C {0.01, 0.1, 1, 10}
  d  EfficientNet-B0 trained on lung-masked images (A20 recipe via armd_train; their augmentation = none; validation metric =
     clean-validation AUROC) + mask_cmc on the A21 grid
  a  mask_cmc on the best SilverLining variant's classifier (512-d penultimate features of its cleaned, lung-masked images;
     written by p9_features_a.py in their environment), one head per seed; C {0.01, 0.1, 1, 10}
  masking alone (location check): DINOv2 on lung-masked images + plain logistic head, vs the same on unmasked images
Primary metric: AUROC on the counter-shortcut half of test_counter (A49); clean half beside.

Stages (each skips finished work):  centroids | render S | features_bc S | armd S | heads S
    python scripts/replication/p9_arms.py <stage> [--setting pnu_spatial]
"""
import argparse, json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np, pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "round8"), str(ROOT / "scripts" / "replication")]
D = Path(os.environ.get("WTSS_DATA", "/workspace/data"))
SL = D / "replication" / "silverlining"; W = SL / "arms"; W.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results/replication/silverlining/arms"; RES.mkdir(parents=True, exist_ok=True)
CLONE = "/workspace/third_party/silverlining_loc"
NPZ = D / "medmnist" / "pneumoniamnist_224.npz"
CS = (0.01, 0.1, 1.0, 10.0)
SPLITS = {"fit": "train", "val": "valid", "test_counter": "test"}
SETTINGS = ("pnu_spatial", "pnu_spectral", "pnu_both", "pnu_spatial_loc")


def rois():
    z = np.load(SL / "lung_roi224.npz")
    out = {}
    for k, s in (("fit", "train"), ("val", "val"), ("test_counter", "test")):
        u = np.maximum(z[f"{s}_left"], z[f"{s}_right"]).astype(bool)
        empty = u.reshape(len(u), -1).sum(1) == 0
        u[empty] = True
        out[k] = (u, empty)
    return out


# ---------------------------------------------------------------------------------------------- location-variant centroids
def centroids():
    """'R' (class 0) at the centroid of the image-left lung (PSPNet 'Right Lung'), 'L' (class 1) at the image-right lung
    (PSPNet 'Left Lung'); empty lung -> union centroid; empty union -> NaN (their corner)."""
    z = np.load(SL / "lung_roi224.npz"); out, summ = {}, {}
    def c(m):
        yy, xx = np.nonzero(m); return (xx.mean(), yy.mean()) if len(xx) else (np.nan, np.nan)
    for s in ("train", "val", "test"):
        L, R = z[f"{s}_left"], z[f"{s}_right"]; n = len(L)
        cR, cL, nfb, ncorner = np.zeros((n, 2)), np.zeros((n, 2)), 0, 0
        for i in range(n):
            u = np.maximum(L[i], R[i])
            for arr, lung in ((cR, R[i]), (cL, L[i])):
                v = c(lung)
                if np.isnan(v[0]):
                    v = c(u); nfb += 1
                    if np.isnan(v[0]):
                        ncorner += 1
                arr[i] = v
        out[f"{s}_R"], out[f"{s}_L"] = cR, cL
        summ[s] = {"n": n, "lung_fallback_to_union": nfb, "letters_kept_in_corner": ncorner}
    np.savez(SL / "loc_centroids.npz", **out)
    (ROOT / "results/replication/silverlining/loc_centroids_summary.json").write_text(json.dumps(summ, indent=1))
    print(summ)


# ---------------------------------------------------------------------------------------------- render their images
def render(st):
    f = W / f"render_{st}.npz"
    if f.exists():
        return
    os.environ["SLVR_PNU_DIR"] = str(NPZ); os.environ["SLVR_LOC_CENTROIDS"] = str(SL / "loc_centroids.npz")
    sys.path.insert(0, CLONE)
    from dataloaders import pnu_dataset as P
    import inspect
    src = inspect.getsource(P.get_dataloaders)
    r1, r2 = .95, .05
    base = "pnu_spatial" if st == "pnu_spatial_loc" else st
    key = {"pnu_spatial": 1, "pnu_spectral": 2, "pnu_both": 3}[base]
    names = {1: "spatial", 2: "spectral", 3: "both"}
    tr = {k: (0.0, v) for k, v in (("spatial", 1), ("spectral", 2), ("both", 3))}; tr[names[key]] = (r1, key); tr["none"] = (r2, 0)
    te = {k: (0.0, v) for k, v in (("spatial", 1), ("spectral", 2), ("both", 3))}; te[names[key]] = (.50, key); te["none"] = (.50, 0)
    assert f"'{names[key]}':(r1,{key})" in src.replace(" ", "")   # same splits as their get_dataloaders
    loc = os.environ["SLVR_LOC_CENTROIDS"] if st == "pnu_spatial_loc" else None
    ds = {"fit": P.PnuDataset(split="train", bias_perc=tr, loc=loc), "val": P.PnuDataset(split="valid", bias_perc=te, loc=loc),
          "test_counter": P.PnuDataset(split="test", bias_perc=te, counter_bias=True, loc=loc)}
    out = {}
    for k, d in ds.items():
        X = np.zeros((len(d), 224, 224, 3), np.uint8)
        for j in range(len(d)):
            ii, lab, b = int(d.df.img_idx[j]), int(d.df.labels[j]), int(d.df.bias_labels[j])
            img = Image.fromarray(d.images[ii]).convert("RGB")
            X[j] = np.asarray(d.apply_bias(img, lab, b, counter_bias=d.counter_bias, img_idx=ii))
        out[f"X_{k}"], out[f"y_{k}"], out[f"b_{k}"] = X, d.df.labels.to_numpy().astype(int), d.df.bias_labels.to_numpy().astype(int)
        out[f"idx_{k}"] = d.df.img_idx.to_numpy()
        print(st, k, X.shape, np.bincount(out[f"b_{k}"]), flush=True)
    np.savez(f, **out)


def load(st):
    z = np.load(W / f"render_{st}.npz"); R = rois()
    return {k: (z[f"X_{k}"], z[f"y_{k}"], z[f"b_{k}"], z[f"idx_{k}"], R[k][0][z[f"idx_{k}"]]) for k in SPLITS}


def flags(b):
    return np.stack([np.isin(b, (1, 3)), np.isin(b, (2, 3))], 1).astype(int)   # marker, brightness


def used_flags(y, A):
    keep = []
    for j in range(A.shape[1]):
        ct = pd.crosstab(A[:, j], y).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        if (ct >= 3).all().all():
            keep.append(j)
    # identical columns (pnu_both: marker == brightness) -> one direction
    out = []
    for j in keep:
        if not any(np.array_equal(A[:, j], A[:, k]) for k in out):
            out.append(j)
    return out


# ---------------------------------------------------------------------------------------------- arms b, c features (GPU)
def features_bc(st):
    from wtss.umte import UMtE
    f = W / f"dino518_{st}.npz"
    if f.exists():
        return
    S = load(st); um = UMtE("dino518", device="cuda", seed=0, batch_size=16); out = {}
    for k, (X, y, b, idx, R) in S.items():
        out[f"masked_{k}"] = np.concatenate([um.masked_features([Image.fromarray(x) for x in X[s:s + 256]], list(R[s:s + 256]))
                                             for s in range(0, len(X), 256)])
        out[f"plain_{k}"] = np.concatenate([um.masked_features([Image.fromarray(x) for x in X[s:s + 256]], None)
                                            for s in range(0, len(X), 256)])
        print(st, k, out[f"masked_{k}"].shape, flush=True)
    X, y, b, idx, R = S["fit"]
    keys = [f"{st}|fit|{i}" for i in idx]
    out["insert_fit"] = np.concatenate([um.masked_features([Image.fromarray(x) for x in X[s:s + 256]], list(R[s:s + 256]), insert=True,
                                                           keys=keys[s:s + 256]) for s in range(0, len(X), 256)])
    np.savez(f, **out)


# ---------------------------------------------------------------------------------------------- arm d (GPU)
class P9Setting:
    n_out = 2
    sets = ("fit", "val", "test_counter")
    train_set, val_sets = "fit", ("val",)

    def __init__(self, st):
        from wtss.ops import apply_roi_mask
        self.st, self.KEY = st, f"p9_{st}"
        self.S = load(st); self.dir = W / "armd" / self.KEY; self.dir.mkdir(parents=True, exist_ok=True)
        for k, (X, y, b, idx, R) in self.S.items():
            p = self.dir / f"masked_{k}.npy"
            if not p.exists():
                np.save(p, np.stack([np.asarray(apply_roi_mask(Image.fromarray(x), r)) for x, r in zip(X, R)]))

    def dataset(self, k, train):
        import armd_train as A
        return A.CachedNpy(str(self.dir / f"masked_{k}.npy"), self.S[k][1])   # their augmentation: none (augment=False)

    def val_metric(self, preds):
        from sklearn.metrics import roc_auc_score
        y, p = preds["val"]; clean = self.S["val"][2] == 0
        return float(roc_auc_score(y[clean], (p[:, 1] - p[:, 0])[clean]))   # A49: clean-validation AUROC

    def labels(self, k):
        X, y, b, idx, R = self.S[k]; return y, flags(b)


def armd(st, workers):
    import armd_train as A
    S = P9Setting(st); out = S.dir
    if not (out / "TRAIN_DONE").exists():
        A.train(S, out, workers)
    if not (out / "features.npz").exists():
        A.features(S, out, workers)


# ---------------------------------------------------------------------------------------------- heads (CPU)
def _select(Xs, ys, clean_val, A, modes, grid):
    import candidates as CA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    best, sel = None, []
    for mode in modes:
        if mode is None or A.shape[1] == 0:
            Z, mode = Xs, None
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["fit"], ys["fit"], A[:, j], mode) for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); Q = q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]
            P = CA.Projector(Q); Z = {s: P(v) for s, v in Xs.items()}
        for C in grid:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(Z["fit"], ys["fit"])
            v = float(roc_auc_score(ys["val"][clean_val], clf.decision_function(Z["val"])[clean_val]))
            sel.append({"mode": mode or "none", "C": C, "val_clean_auroc": v})
            if best is None or v > best[1]:
                best = (clf, v, mode or "none", C, Z)
    clf, v, mode, C, Z = best
    return clf.decision_function(Z["test_counter"]), {"mode": mode, "C": C, "val_clean_auroc": v,
                                                      "C_edge": "lowest" if C == grid[0] else "highest" if C == grid[-1] else ""}, sel


def heads(st):
    import candidates as CA
    import armd_train as A
    from sklearn.metrics import roc_auc_score
    from wtss.methods.insertion import fit_difference_subspace
    S = load(st); ys = {k: v[1] for k, v in S.items()}; bt = S["test_counter"][2]
    Af = flags(S["fit"][2]); used = used_flags(ys["fit"], Af); Afl = Af[:, used]
    clean_val = S["val"][2] == 0
    z = np.load(W / f"dino518_{st}.npz")
    Xb = {k: z[f"masked_{k}"] for k in SPLITS}; Xp = {k: z[f"plain_{k}"] for k in SPLITS}
    arms = {"b_dino518_mask_cmc": [_select(Xb, ys, clean_val, Afl, CA.CMC_MODES, CS)]}
    er = fit_difference_subspace(Xb["fit"], z["insert_fit"], energy=0.90, max_k=64, seed=0)
    arms["c_umte"] = [_select({k: er(v) for k, v in Xb.items()}, ys, clean_val, Afl[:, :0], (None,), CS)]
    arms["mask_alone_dino518"] = [_select(Xb, ys, clean_val, Afl[:, :0], (None,), CS)]
    arms["plain_dino518"] = [_select(Xp, ys, clean_val, Afl[:, :0], (None,), CS)]
    fd = W / "armd" / f"p9_{st}" / "features.npz"
    if fd.exists():
        F = np.load(fd); arms["d_effb0_mask_cmc"] = [_select({k: F[k] for k in SPLITS}, ys, clean_val, Afl, CA.CMC_MODES, A.CS)]
    fa = sorted((W / "a").glob(f"{st}_seed*.npz"))
    if fa:
        per = []
        for f in fa:
            g = np.load(f); assert all(np.array_equal(g[f"idx_{k}"], S[k][3]) for k in SPLITS), f
            per.append(_select({k: g[f"X_{k}"] for k in SPLITS}, ys, clean_val, Afl, CA.CMC_MODES, CS))
        arms["a_slvr_mask_cmc"] = per
    rows, scores, sels = [], [], []
    for name, per in arms.items():
        for j, (sc, info, sel) in enumerate(per):
            seed = int(fa[j].stem.split("seed")[1]) if name == "a_slvr_mask_cmc" else "all"
            y = ys["test_counter"]
            rows.append({"setting": st, "arm": name, "seed": seed, "flags": ",".join(("marker", "brightness")[u] for u in used),
                         "counter_shortcut_auroc": roc_auc_score(y[bt != 0], sc[bt != 0]), "clean_half_auroc": roc_auc_score(y[bt == 0], sc[bt == 0]),
                         "all_auroc": roc_auc_score(y, sc), **info})
            sels.append(pd.DataFrame(sel).assign(setting=st, arm=name, seed=seed))
            scores.append(pd.DataFrame({"setting": st, "method": name, "seed": seed, "img_idx": S["test_counter"][3], "label": y,
                                        "bias_label": bt, "score": sc}))
    pd.DataFrame(rows).to_csv(RES / f"heads_{st}.csv", index=False, float_format="%.6f")
    pd.concat(scores).to_csv(RES / f"scores_{st}.csv.gz", index=False, float_format="%.6f")
    pd.concat(sels).to_csv(RES / f"selection_{st}.csv", index=False, float_format="%.6f")
    n_empty = {k: int(rois()[k][1][S[k][3]].sum()) for k in SPLITS}
    (RES / f"heads_{st}.json").write_text(json.dumps({"used_flags": [("marker", "brightness")[u] for u in used],
                                                      "empty_lung_mask_whole_image": n_empty}, indent=1))
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--setting", default="pnu_spatial")
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    if a.stage == "centroids":
        centroids()
    else:
        {"render": render, "features_bc": features_bc, "armd": lambda s: armd(s, a.workers), "heads": heads}[a.stage](a.setting)
