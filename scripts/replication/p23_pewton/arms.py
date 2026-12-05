"""Thesis arms on Pewton et al.'s OWN test (real dark-corner artifacts, 4,125 test images; large-DCA subset reported apart).
Information our arms use = what Pewton's realistic-DCA model uses: the clean training images and their synthetic realistic-DCA
copies (build_sets.py), so the artifact flag A = 1 for the synthetic-DCA copy, 0 for the clean original.
Lesion ROI = shared lesion U-Net (HAM10000 masks; /workspace/data/shared/lesion_unet), computed on the clean image and reused for
its synthetic copy; on the test images (real DCA) directly. Outside the ROI = wtss mean colour (UMtE.masked_features).
  b   DINOv2 ViT-B/14 @ 518, lesion-masked + mask_cmc (A = DCA flag; mode pooled / per_class)
  c   U-MtE (label-free difference subspace of masked vs generic-overlay views of the training images)
  mask_alone  DINOv2 lesion-masked + logistic head;   erm  DINOv2 unmasked + logistic head
  (a = mask_cmc on the competitor's own features is not run: their trained networks are not kept / released.)
Heads: class-balanced logistic regression, C in {0.001..10}, selected on validation AUROC (clean + synthetic-DCA validation
images, as the competitor's realistic model is validated); each test set scored once.
Comparison with Pewton's realistic-DCA model (5 seeds): paired image bootstrap crossed with seeds (wtss.replication_stats),
metrics auroc (standard), accuracy, macro_f1; micro-averaged AUC (their reporting) given as point values; Holm over b, c.

    python scripts/replication/p23_pewton/arms.py feats | heads
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/round8")]
W = Path("/workspace/data/p23_pewton"); RES = ROOT / "results/replication/pewton"
CS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0, 10.0)


def table():
    D = pd.read_csv(W / "all_splits.csv"); have = {p.name for p in (W / "img224").iterdir()}
    D = D[D.img_name.isin(have)].drop_duplicates(["img_name", "csv"]).reset_index(drop=True)
    D["y"] = D.csv.str.endswith("_mel").astype(int)                        # 1 = melanoma (positive)
    D["part"] = D.csv.str.split("_").str[0]
    rows = []
    for _, r in D.iterrows():
        rows.append({**r, "dca": 0, "path": str(W / "img224" / r.img_name)})
        if r.part in ("train", "val"):
            rows.append({**r, "dca": 1, "path": str(W / "sets" / "realistic" / r.img_name)})
    return pd.DataFrame(rows)


def masks(T):
    import cv2, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
    net = smp.Unet("resnet34", encoder_weights=None, classes=1).cuda()
    net.load_state_dict(torch.load("/workspace/data/shared/lesion_unet/unet_resnet34_384.pt", map_location="cuda")); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    U = T[T.dca == 0].drop_duplicates("img_name"); M = {}
    for i in range(0, len(U), 64):
        b = U.iloc[i:i + 64]; x = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in b.path])).cuda()
        x = (F.interpolate(x.permute(0, 3, 1, 2).float() / 255, size=384, mode="bilinear") - mean) / std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pr = (torch.sigmoid(net(x)).float() + torch.sigmoid(net(x.flip(3))).float().flip(3)) / 2
        pr = (F.interpolate(pr, size=224, mode="bilinear")[:, 0] > 0.5).cpu().numpy().astype(np.uint8)
        for n, m in zip(b.img_name, pr):
            k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            if k > 2: m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            M[n] = m if m.sum() else np.ones_like(m)
    return M


def feats():
    from wtss.umte import UMtE
    T = table(); T.to_csv(W / "arms_table.csv", index=False); M = masks(T)
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32); out = {}
    for view in ("masked", "plain", "insert"):
        sel = T if view != "insert" else T[T.part == "train"]
        F = []
        for k in range(0, len(sel), 256):
            b = sel.iloc[k:k + 256]; ims = [Image.open(p).convert("RGB") for p in b.path]
            rr = [M[n] for n in b.img_name] if view != "plain" else None
            F.append(um.masked_features(ims, rr, insert=view == "insert", keys=[f"p23|{n}|{d}" for n, d in zip(b.img_name, b.dca)]))
        out[view] = np.concatenate(F); print(view, out[view].shape, flush=True)
    np.savez(W / "dino518.npz", **out); np.save(W / "roi_area.npy", np.array([M[n].mean() for n in T.img_name]))
    print("FEATS_DONE", flush=True)


def select(Xs, y, A, modes):
    import candidates as CA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    best = None
    for mode in modes:
        if mode is None:
            Z = Xs
        else:
            Q = CA.cmc_directions(Xs["train"], y["train"], A, mode); q, rr = np.linalg.qr(Q)
            P = CA.Projector(q[:, np.abs(np.diag(rr)) > 1e-10 * max(1.0, np.abs(rr).max())]); Z = {s: P(v) for s, v in Xs.items()}
        for C in CS:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear", random_state=0).fit(Z["train"], y["train"])
            v = float(roc_auc_score(y["val"], clf.decision_function(Z["val"])))
            if best is None or v > best[0]: best = (v, mode or "none", C, clf.decision_function(Z["test"]))
    return best


def heads():
    from sklearn.metrics import roc_auc_score
    from wtss.methods.insertion import fit_difference_subspace
    from wtss.replication_stats import paired_bootstrap, holm
    T = pd.read_csv(W / "arms_table.csv"); D = np.load(W / "dino518.npz")
    idx = {s: np.flatnonzero((T.part == s).to_numpy()) for s in ("train", "val", "test")}
    y = {s: T.y.to_numpy()[idx[s]] for s in idx}; A = T.dca.to_numpy()[idx["train"]]
    sub = lambda F: {s: F[idx[s]] for s in idx}; Xm = sub(D["masked"])
    arms = {"b_dino518_mask_cmc": select(Xm, y, A, ("pooled", "per_class")),
            "mask_alone_dino518": select(Xm, y, A, (None,)),
            "erm_dino518": select(sub(D["plain"]), y, A, (None,))}
    er = fit_difference_subspace(Xm["train"], D["insert"], energy=0.90, max_k=64, seed=0)
    arms["c_umte"] = select({s: er(v) for s, v in Xm.items()}, y, A, (None,))
    te = T.iloc[idx["test"]].reset_index(drop=True); yt = te.y.to_numpy(); large = te.csv.str.contains("large").to_numpy()
    theirs = {s: pd.read_csv(RES / f"realistic_seed{s}_test.csv.gz") for s in range(5)}
    micro = lambda yy, p: roc_auc_score(np.c_[yy, 1 - yy].ravel(), np.c_[p, 1 - p].ravel())
    rows, scores = [], []
    for name, (v, mode, C, dec) in arms.items():
        scores.append(te[["img_name", "csv", "y"]].assign(method=name, score=dec))
        for subset, msk in (("all", np.ones(len(te), bool)), ("large", large)):
            S = {}
            for s, th in theirs.items():
                th = th.drop_duplicates(["img_name", "csv"]).set_index(["img_name", "csv"]).loc[list(zip(te.img_name[msk], te.csv[msk]))]; pm = th.p_mel.to_numpy()
                S[s] = (te.img_name[msk].tolist(), yt[msk], dec[msk], pm)
            r = {"arm": name, "subset": subset, "mode": mode, "C": C, "val_auroc": v,
                 "ours_micro_auc": micro(yt[msk], 1 / (1 + np.exp(-dec[msk]))),
                 "theirs_micro_auc": float(np.mean([micro(S[s][1], S[s][3]) for s in S]))}
            for metric in ("auroc", "accuracy", "macro_f1"):
                Sm = S if metric == "auroc" else {s: (a, b, np.c_[-c, c], np.c_[1 - d, d]) for s, (a, b, c, d) in S.items()}
                bt = paired_bootstrap(Sm, metric)
                r.update({f"{metric}_ours": bt["ours_mean"], f"{metric}_theirs": bt["theirs_mean"],
                          f"{metric}_diff": bt["delta"], f"{metric}_lo": bt["ci95_lo"], f"{metric}_hi": bt["ci95_hi"], f"{metric}_p": bt["p_boot_two_sided"]})
            rows.append(r)
    R = pd.DataFrame(rows)
    for subset in ("all", "large"):
        for metric in ("auroc", "accuracy", "macro_f1"):
            m = (R.subset == subset) & R.arm.isin(["b_dino518_mask_cmc", "c_umte"])
            R.loc[m, f"{metric}_p_holm"] = holm(R.loc[m, f"{metric}_p"].tolist())
    R.to_csv(RES / "arms_comparison.csv", index=False); pd.concat(scores).to_csv(RES / "arms_scores.csv.gz", index=False)
    pd.set_option("display.width", 250)
    print(R[["arm", "subset", "auroc_ours", "auroc_theirs", "auroc_diff", "auroc_lo", "auroc_p_holm", "accuracy_ours", "accuracy_theirs",
             "accuracy_diff", "accuracy_lo", "accuracy_p_holm", "ours_micro_auc", "theirs_micro_auc"]].round(3).to_string())


if __name__ == "__main__":
    {"feats": feats, "heads": heads}[sys.argv[1]]()
