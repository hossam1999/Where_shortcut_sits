"""P13 (A63-P13) arms a-d, ERM and "ROI masking alone" on the rebuilt HAM10000 test (lesion ROI = HAM10000 manual masks, A39).

Selection for every head = macro-F1 on the inner validation split `train_val` (10 % of the 8,012 training images); heads are fit
on `train_fit`; never on the calibration or test set. Each arm is scored once on `test`.
Artifact flags = Bissoto's inferred ISIC 2019 artifacts (> 0.6), the 7 registered artifacts; images without an annotation row
are excluded from the delta estimates (`allowed`), never relabelled.

Stages:
  flags     -> W/flags.npz + results/replication/biigma/flags_summary.json
  bc        DINOv2 ViT-B/14 @ 518: lesion-masked / unmasked / insertion view (U-MtE)           (GPU)
  armd      EfficientNet-B0 on lesion-masked 224-px images (A20 recipe via armd_train), features (GPU)
  a         GAP(R_CA) features of each final BIIGMA-Net seed on lesion-masked 224-px images     (GPU; after the final runs)
  heads     selection + test scores -> results/replication/biigma/arms_{heads,selection}.csv, arms_scores.csv.gz
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication")]
from data import W, RAW, CLASSES  # noqa: E402

RES = ROOT / "results/replication/biigma"
ARTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches"]
SPL = ("train_fit", "train_val", "test")
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)        # A21
SEEDS = (0, 1, 2, 3, 4)


def index():
    idx = pd.read_csv(W / "index.csv"); sp = json.load(open(W / "splits.json"))
    pos = {i: k for k, i in enumerate(idx.image_id)}
    return idx, {s: np.array([pos[i] for i in sp[s]]) for s in SPL}, sp


def flags():
    idx, P, sp = index()
    ann = pd.read_csv(RAW / "isic_inferred_wocarcinoma.csv").set_index("image")
    have = idx.image_id.isin(ann.index).to_numpy()
    A = np.zeros((len(idx), len(ARTS)), np.int8)
    A[have] = (ann.loc[idx.image_id[have], ARTS].to_numpy() > 0.6).astype(np.int8)
    np.savez(W / "flags.npz", A=A, have=have)
    summ = {"annotated": int(have.sum()), "of": len(idx),
            "annotated_by_class": {c: int(have[idx.y == k].sum()) for k, c in enumerate(CLASSES)},
            "n_by_class": {c: int((idx.y == k).sum()) for k, c in enumerate(CLASSES)}}
    tf = P["train_fit"]
    for j, a in enumerate(ARTS):
        summ[a] = {"train_fit_with": {c: int(((A[tf, j] == 1) & have[tf] & (idx.y.to_numpy()[tf] == k)).sum()) for k, c in enumerate(CLASSES)},
                   "test_with": int(((A[P["test"], j] == 1) & have[P["test"]]).sum()),
                   "test_without": int(((A[P["test"], j] == 0) & have[P["test"]]).sum())}
    json.dump(summ, open(RES / "flags_summary.json", "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("annotated", "annotated_by_class")}, indent=1))


def used_flags(y, A, have):
    """A41: a flag is used if every class that has annotated fit images has >= 3 with it and >= 3 without it. Classes with no
    annotated fit image (bcc: Bissoto's file excludes carcinoma) cannot contribute a delta and are skipped (STATUS, P13)."""
    keep = []
    cls = [k for k in range(7) if (have & (y == k)).any()]
    for j in range(A.shape[1]):
        ok = all(((A[:, j] == 1) & have & (y == k)).sum() >= 3 and ((A[:, j] == 0) & have & (y == k)).sum() >= 3 for k in cls)
        if ok:
            keep.append(j)
    return keep


def masked224(X, M):
    from wtss.utils import MEAN_RGB
    Y = X.copy()
    Y[M == 0] = np.asarray(MEAN_RGB, np.uint8)
    return Y


def bc():
    from PIL import Image
    from wtss.umte import UMtE
    f = W / "dino518.npz"
    if f.exists():
        return
    idx, P, _ = index()
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32); out = {}
    img = lambda i: Image.open(W / "images" / f"{idx.image_id[i]}.jpg").convert("RGB")
    msk = lambda i: str(W / "masks" / f"{idx.image_id[i]}_segmentation.png")
    for s in SPL:
        ii = P[s]
        for view in ("masked", "plain") + (("insert",) if s == "train_fit" else ()):
            feats = []
            for k in range(0, len(ii), 128):
                ims = [img(i) for i in ii[k:k + 128]]
                rr = [msk(i) for i in ii[k:k + 128]] if view != "plain" else None
                keys = [f"p13|{idx.image_id[i]}" for i in ii[k:k + 128]]
                feats.append(um.masked_features(ims, rr, insert=view == "insert", keys=keys))
            out[f"{view}_{s}"] = np.concatenate(feats)
            print("bc", view, s, out[f"{view}_{s}"].shape, flush=True)
    np.savez(f, **out)


class P13Setting:
    n_out = 7
    sets = SPL
    train_set, val_sets = "train_fit", ("train_val",)

    def __init__(self):
        idx, self.P, _ = index()
        self.y = idx.y.to_numpy()
        self.dir = W / "armd"; self.dir.mkdir(parents=True, exist_ok=True)
        X = np.load(W / "images224.npy", mmap_mode="r"); M = np.load(W / "masks224.npy", mmap_mode="r")
        for s in SPL:
            p = self.dir / f"masked224_{s}.npy"
            if not p.exists():
                np.save(p, masked224(np.asarray(X[self.P[s]]), np.asarray(M[self.P[s]])))

    def dataset(self, k, train):
        import armd_train as A
        return A.CachedNpy(str(self.dir / f"masked224_{k}.npy"), self.y[self.P[k]])   # BIIGMA-Net uses no augmentation

    def val_metric(self, preds):
        from sklearn.metrics import f1_score
        y, p = preds["train_val"]; return float(f1_score(y, p.argmax(1), average="macro"))

    def labels(self, k):
        return self.y[self.P[k]], None


def armd(workers=12):
    import armd_train as A
    S = P13Setting(); out = S.dir / "seed1234"; out.mkdir(exist_ok=True); A.SEED = 1234
    if not (out / "TRAIN_DONE").exists():
        A.train(S, out, workers)
    if not (out / "features.npz").exists():
        A.features(S, out, workers)
    print("armd", json.loads((out / "TRAIN_DONE").read_text()), flush=True)


def a_features():
    import torch
    from model import BIIGMA
    idx, P, _ = index()
    X = np.load(W / "images224.npy", mmap_mode="r"); M = np.load(W / "masks224.npy", mmap_mode="r")
    frozen = json.load(open(RES / "calibration_frozen.json"))["frozen_method"]
    for s in SEEDS:
        f = W / f"a_feats_seed{s}.npz"
        mp = W / "runs" / f"final_biigma_seed{s}" / "model.pt"
        if f.exists() or not mp.exists():
            continue
        m = BIIGMA(adapter_width=int(frozen["aw"])).cuda(); m.load_state_dict(torch.load(mp, map_location="cuda")); m.eval()
        out = {}
        for sp in SPL:
            Xm = masked224(np.asarray(X[P[sp]]), np.asarray(M[P[sp]]))
            F = []
            with torch.no_grad():
                for k in range(0, len(Xm), 128):
                    x = torch.from_numpy(Xm[k:k + 128]).permute(0, 3, 1, 2).cuda()
                    F.append(m(x)["feat"].float().cpu().numpy())
            out[sp] = np.concatenate(F)
        np.savez(f, **out); print("a seed", s, {k: v.shape for k, v in out.items()}, flush=True)


def _fit_one(Ztr, ytr, Zva, yva, Zte, C):
    """One head: class-balanced multinomial logistic regression (lbfgs, max_iter 5000), single-threaded (engineering only)."""
    from threadpoolctl import threadpool_limits
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    with threadpool_limits(1):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=0).fit(Ztr, ytr)
        return float(f1_score(yva, clf.predict(Zva), average="macro")), clf.decision_function(Zte)


def _select(Xs, y, A, have_fit, modes, grid):
    """Same fits and the same first-maximum selection as a sequential loop over (mode, C); fits run in parallel processes."""
    import candidates as CA
    from joblib import Parallel, delayed
    Zs = []
    for mode in modes:
        if mode is None or A.shape[1] == 0:
            Z, mname = Xs, "none"
        else:
            Q = np.concatenate([CA.cmc_directions(Xs["train_fit"][have_fit], y["train_fit"][have_fit], A[have_fit, j], mode)
                                for j in range(A.shape[1])], 1)
            q, rr = np.linalg.qr(Q); Q = q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]
            Pj = CA.Projector(Q); Z = {s: Pj(v) for s, v in Xs.items()}; mname = mode
        Zs.append((mname, Z))
    jobs = [(mname, Z, C) for mname, Z in Zs for C in grid]
    out = Parallel(n_jobs=min(len(jobs), 40))(delayed(_fit_one)(Z["train_fit"], y["train_fit"], Z["train_val"], y["train_val"],
                                                                 Z["test"], C) for _, Z, C in jobs)
    best, sel = None, []
    for (mname, _, C), (v, dec) in zip(jobs, out):
        sel.append({"mode": mname, "C": C, "val_macro_f1": v})
        if best is None or v > best[0]:
            best = (v, mname, C, dec)
    v, mname, C, dec = best
    return dec, {"mode": mname, "C": C, "val_macro_f1": v,
                 "C_edge": "lowest" if C == grid[0] else "highest" if C == grid[-1] else ""}, sel


def heads():
    import candidates as CA
    from sklearn.metrics import f1_score
    from wtss.methods.insertion import fit_difference_subspace
    idx, P, sp = index()
    fl = np.load(W / "flags.npz"); Aall, have = fl["A"], fl["have"]
    y = {s: idx.y.to_numpy()[P[s]] for s in SPL}
    used = used_flags(y["train_fit"], Aall[P["train_fit"]], have[P["train_fit"]])
    Af, hf = Aall[P["train_fit"]][:, used], have[P["train_fit"]]
    arms = {}
    z = np.load(W / "dino518.npz"); Xb = {s: z[f"masked_{s}"] for s in SPL}
    arms["b_dino518_mask_cmc"] = {0: _select(Xb, y, Af, hf, CA.CMC_MODES, CS)}
    er = fit_difference_subspace(Xb["train_fit"], z["insert_train_fit"], energy=0.90, max_k=64, seed=0)
    arms["c_umte"] = {0: _select({s: er(v) for s, v in Xb.items()}, y, Af[:, :0], hf, (None,), CS)}
    arms["mask_alone_dino518"] = {0: _select(Xb, y, Af[:, :0], hf, (None,), CS)}
    arms["erm_dino518"] = {0: _select({s: z[f"plain_{s}"] for s in SPL}, y, Af[:, :0], hf, (None,), CS)}
    fd = W / "armd" / "seed1234" / "features.npz"
    if fd.exists():
        F = np.load(fd); arms["d_effb0_mask_cmc"] = {1234: _select({s: F[s] for s in SPL}, y, Af, hf, CA.CMC_MODES, CS)}
    per = {}
    for s in SEEDS:
        fa = W / f"a_feats_seed{s}.npz"
        if fa.exists():
            F = np.load(fa); per[s] = _select({k: F[k] for k in SPL}, y, Af, hf, CA.CMC_MODES, CS)
    if per:
        arms["a_biigma_mask_cmc"] = per
    rows, scores, sels = [], [], []
    ids = np.array(sp["test"])
    for name, d in arms.items():
        for seed, (sc, info, sel) in d.items():
            p = sc.argmax(1)
            rows.append({"arm": name, "seed": seed, "flags_used": ",".join(ARTS[j] for j in used),
                         "test_macro_f1": float(f1_score(y["test"], p, average="macro")), "test_accuracy": float((p == y["test"]).mean()),
                         **info})
            sels.append(pd.DataFrame(sel).assign(arm=name, seed=seed))
            df = pd.DataFrame(sc, columns=[f"s_{c}" for c in CLASSES]); df.insert(0, "label", y["test"]); df.insert(0, "image_id", ids)
            scores.append(df.assign(method=name, seed=seed))
    pd.DataFrame(rows).to_csv(RES / "arms_heads.csv", index=False, float_format="%.6f")
    pd.concat(sels).to_csv(RES / "arms_selection.csv", index=False, float_format="%.6f")
    pd.concat(scores).to_csv(RES / "arms_scores.csv.gz", index=False, float_format="%.6f")
    print(pd.DataFrame(rows)[["arm", "seed", "test_macro_f1", "test_accuracy", "mode", "C", "val_macro_f1"]].to_string())


if __name__ == "__main__":
    {"flags": flags, "bc": bc, "armd": armd, "a": a_features, "heads": heads}[sys.argv[1]]()
