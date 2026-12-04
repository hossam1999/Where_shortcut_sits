"""Thesis location test inside CBDebug's own environment (same trap splits, images, BioMedCLIP PCBM pipeline, arms).

Synthetic artifact (thesis Phase 4, skin, section 5): a filled black disc, diameter 0.12 x image width (27 px at 224), placed per
image by wtss.synthetic.find_best_placements_for_mask on the image's lesion mask (shared U-Net):
  outside: box overlap <= 0.02;  inside: box overlap >= 0.95.  Only images where BOTH are feasible are used (both variants
  therefore use the same images).
Presence (wtss.synthetic.presence_vector, seed 0): train = train_corr (disc on 90 % of malignant, 10 % of benign); val and test =
test_rev (10 % / 90 %) — val is drawn from the trap-set test CSV as in DISC/CBDebug; plus a clean test (no disc).
Per variant and split: CBDebug pipeline (Original, Reweight, CBDebug; seeds 1-3, the same fixed feedback rule) and our arms
(a, b, c, d, ERM, ROI masking alone; selection on validation AUROC). Primary metric: reversed-test AUROC; clean AUROC beside.

    python scripts/replication/p16_cbdebug/location.py build | embed | armd | run | heads | compare
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts/round8"), str(ROOT / "scripts/replication")]
from data import W, load, image_id, ARTS  # noqa: E402

L = W / "location"
RES = ROOT / "results/replication/cbdebug/location"
D = 27
VARIANTS = ("outside", "inside")
SPL = ("train", "val", "test")


def build():
    from PIL import Image, ImageDraw
    from wtss.synthetic import find_best_placements_for_mask, presence_vector
    L.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    X, pos, sp = load(); M = np.load(W / "masks224.npy")
    ids = list(pos)
    place, feas = {}, []
    for i in ids:
        p = find_best_placements_for_mask(M[pos[i]], i, [0.0, 1.0], D, D)
        place[i] = p
        if p["0.00"]["achieved"] <= 0.02 and p["1.00"]["achieved"] >= 0.95:
            feas.append(i)
    feas = sorted(feas); fpos = {i: k for k, i in enumerate(feas)}
    out = {}
    for v, key in (("outside", "0.00"), ("inside", "1.00")):
        Y = np.zeros((len(feas), 224, 224, 3), np.uint8)
        for k, i in enumerate(feas):
            im = Image.fromarray(X[pos[i]]); d = ImageDraw.Draw(im)
            x, y = place[i][key]["x"], place[i][key]["y"]
            d.ellipse([x, y, x + D - 1, y + D - 1], fill=(0, 0, 0))
            Y[k] = np.asarray(im)
        out[v] = Y
    np.savez(L / "disc_images.npz", ids=np.array(feas), outside=out["outside"], inside=out["inside"])
    pres, summ = {}, {"feasible": len(feas), "of": len(ids)}
    for k in range(1, 6):
        for s in SPL:
            d = sp[k][s]; keep = [image_id(n) in fpos for n in d["image"]]
            dd = d[keep]; yy = dd["label"].to_numpy().astype(int); ii = [image_id(n) for n in dd["image"]]
            env = "train_corr" if s == "train" else "test_rev"
            pres[(k, s)] = (ii, yy, presence_vector(ii, yy, 0, env))
            summ[f"split{k}_{s}"] = {"n": len(ii), "disc_on_malignant": float(pres[(k, s)][2][yy == 1].mean()),
                                     "disc_on_benign": float(pres[(k, s)][2][yy == 0].mean())}
    pd.to_pickle(pres, L / "presence.pkl")
    json.dump(summ, open(RES / "location_data_summary.json", "w"), indent=1)
    print(json.dumps({k: summ[k] for k in ("feasible", "of", "split1_train", "split1_test")}), flush=True)


def masked(X, M):
    from wtss.utils import MEAN_RGB
    Y = X.copy(); Y[M == 0] = np.asarray(MEAN_RGB, np.uint8); return Y


def embed():
    import torch
    from PIL import Image
    from wtss.umte import UMtE
    from cbdebug import backbone, encode_images
    z = np.load(L / "disc_images.npz"); X, pos, sp = load(); M = np.load(W / "masks224.npy")
    feas = list(z["ids"]); Mf = M[[pos[i] for i in feas]]
    model, _, mean, std = backbone(); out = {}
    for v in VARIANTS:
        out[f"bmc_plain_{v}"] = encode_images(model, z[v], mean, std)
        out[f"bmc_masked_{v}"] = encode_images(model, masked(z[v], Mf), mean, std)
    del model; torch.cuda.empty_cache()
    um = UMtE("dino518", device="cuda", seed=0, batch_size=32)
    for v in VARIANTS:
        ims = [Image.fromarray(x) for x in z[v]]
        for view in ("masked", "plain", "insert"):
            F = []
            for k in range(0, len(ims), 128):
                rr = [Mf[j] for j in range(k, min(k + 128, len(ims)))] if view != "plain" else None
                F.append(um.masked_features(ims[k:k + 128], rr, insert=view == "insert", keys=[f"p16loc|{j}" for j in range(k, k + 128)]))
            out[f"dino_{view}_{v}"] = np.concatenate(F)
        print("embedded", v, flush=True)
    np.savez(L / "features.npz", **out)


def _views(v):
    """per-image feature getter: (backbone, view) -> function(ids, present) -> array, mixing clean and disc versions."""
    zf = np.load(L / "features.npz"); z = {k: zf[k] for k in zf.files}
    fpos = {i: k for k, i in enumerate(np.load(L / "disc_images.npz")["ids"])}
    _, pos, _ = load()
    base = np.load(W / "biomedclip.npz")["E"]; base_m = np.load(W / "a_biomedclip_masked.npy"); dn = np.load(W / "dino518.npz")
    clean = {"bmc_plain": base, "bmc_masked": base_m, "dino_masked": dn["masked"], "dino_plain": dn["plain"], "dino_insert": dn["insert"]}

    def get(name, ids, present):
        a = np.stack([z[f"{name}_{v}"][fpos[i]] if p else clean[name][pos[i]] for i, p in zip(ids, present)])
        return a
    return get


class LocSetting:
    n_out = 2
    sets = SPL
    train_set, val_sets = "train", ("val",)

    def __init__(self, k, v):
        X, pos, sp = load(); M = np.load(W / "masks224.npy"); zf = np.load(L / "disc_images.npz")
        fpos = {i: j for j, i in enumerate(zf["ids"])}; pres = pd.read_pickle(L / "presence.pkl"); Zv = zf[v]
        self.y, self.dir = {}, L / "armd" / f"{v}_split{k}"
        self.dir.mkdir(parents=True, exist_ok=True)
        for s in SPL:
            ii, yy, pp = pres[(k, s)]
            self.y[s] = yy
            p = self.dir / f"masked224_{s}.npy"
            if not p.exists():
                imgs = np.stack([Zv[fpos[i]] if q else X[pos[i]] for i, q in zip(ii, pp)])
                np.save(p, masked(imgs, M[[pos[i] for i in ii]]))

    def dataset(self, k, train):
        import armd_train as A
        return A.CachedNpy(str(self.dir / f"masked224_{k}.npy"), self.y[k])

    def val_metric(self, preds):
        from sklearn.metrics import roc_auc_score
        y, p = preds["val"]; return float(roc_auc_score(y, p[:, 1] - p[:, 0]))

    def labels(self, k):
        return self.y[k], None


def armd(workers=2):
    import armd_train as A
    A.SEED = 1234
    for v in VARIANTS:
        for k in range(1, 6):
            S = LocSetting(k, v); out = S.dir / "seed1234"; out.mkdir(exist_ok=True)
            if not (out / "TRAIN_DONE").exists():
                A.train(S, out, workers)
            if not (out / "features.npz").exists():
                A.features(S, out, workers)
            for f in S.dir.glob("masked224_*.npy"):                        # rebuildable; disk is shared and tight
                f.unlink()
            print("armd", v, k, json.loads((out / "TRAIN_DONE").read_text()), flush=True)


def run():
    """CBDebug pipeline per variant x split x seed on the location data (same code path as cbdebug.run)."""
    import torch
    from sklearn.metrics import roc_auc_score
    from cbdebug import sgd, permutation_weights, backbone, encode_images, LESION_ATTRIBUTES, GAMMA, MIX, SEEDS
    X, pos, sp = load(); zf = np.load(L / "disc_images.npz"); zi = {k: zf[k] for k in zf.files}; fpos = {i: j for j, i in enumerate(zi["ids"])}
    pres = pd.read_pickle(L / "presence.pkl"); T = np.load(W / "biomedclip.npz")["T"]; names = list(np.load(W / "biomedclip.npz")["names"])
    bz = np.load(W / "concepts" / "texture224.npz"); bank = {k: bz[k] for k in bz.files}; tex = {c.replace("_", " "): c for c in bank}
    rule = np.array([(n in tex) and (n not in LESION_ATTRIBUTES) for n in names])
    model, _, mean, std = backbone(); rows, scores = [], []
    for v in VARIANTS:
        get = _views(v)
        for k in range(1, 6):
            P, Y, ids = {}, {}, {}
            for s in SPL:
                ii, yy, pp = pres[(k, s)]; ids[s], Y[s] = ii, yy
                P[s] = get("bmc_plain", ii, pp) @ T.T
            iic, yyc, _ = pres[(k, "test")]
            P["clean"] = get("bmc_plain", iic, np.zeros(len(iic), bool)) @ T.T; Y["clean"] = yyc
            itr, _, ptr = pres[(k, "train")]
            Xtr0 = np.stack([zi[v][fpos[i]] if q else X[pos[i]] for i, q in zip(itr, ptr)])
            for seed in SEEDS:
                np.random.seed(seed); torch.manual_seed(seed)
                orig = sgd(seed).fit(P["train"], Y["train"]); res = {"Original": orig}
                flag = (orig.coef_[0] != 0) & rule; keep = ~flag
                if flag.any():
                    w = permutation_weights(Y["train"], P["train"][:, flag], seed)
                    res["Reweight"] = (sgd(seed).fit(P["train"][:, keep], Y["train"], sample_weight=w), keep)
                    pa = (w.max() - w); pa = (pa / pa.max()) ** GAMMA
                    fj = np.flatnonzero(flag); wts = np.abs(orig.coef_[0, fj]); wts /= wts.sum()
                    rng = np.random.RandomState(seed); Xtr = Xtr0.astype(np.float32)
                    for i in range(len(Xtr)):
                        if rng.rand() <= pa[i]:
                            c = tex[names[fj[rng.choice(len(fj), p=wts)]]]
                            Xtr[i] = MIX * Xtr[i] + (1 - MIX) * bank[c][rng.randint(len(bank[c]))].astype(np.float32)
                    Paug = (encode_images(model, Xtr.round().clip(0, 255).astype(np.uint8), mean, std) @ T.T)[:, keep]
                    res["CBDebug"] = (sgd(seed).fit(Paug, Y["train"], sample_weight=w), keep)
                for m, c in res.items():
                    clf, kk = (c, slice(None)) if m == "Original" else c
                    for tset in ("test", "clean"):
                        sc = clf.decision_function(P[tset][:, kk])
                        rows.append({"variant": v, "split": k, "seed": seed, "method": m, "test": tset,
                                     "auroc": float(roc_auc_score(Y[tset], sc))})
                        scores.append(pd.DataFrame({"variant": v, "split": k, "seed": seed, "method": m, "test": tset,
                                                    "image": iic if tset == "clean" else ids["test"], "label": Y[tset], "score": sc}))
                print(v, k, seed, {r["method"]: round(r["auroc"], 3) for r in rows if r["variant"] == v and r["split"] == k and
                                   r["seed"] == seed and r["test"] == "test"}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "cbdebug_location_runs.csv", index=False)
    pd.concat(scores).to_csv(RES / "cbdebug_location_scores.csv.gz", index=False)
    print(R.groupby(["variant", "test", "method"]).auroc.mean().round(4))


def heads():
    import candidates as CA
    from sklearn.metrics import roc_auc_score
    from wtss.methods.insertion import fit_difference_subspace
    from arms import _select
    pres = pd.read_pickle(L / "presence.pkl"); rows, scores = [], []
    for v in VARIANTS:
        get = _views(v)
        for k in range(1, 6):
            ii = {s: pres[(k, s)][0] for s in SPL}; y = {s: pres[(k, s)][1] for s in SPL}; pp = {s: pres[(k, s)][2] for s in SPL}
            A = pp["train"].astype(int)[:, None]                          # artifact flag = disc present (training only)
            feats = lambda name: {**{s: get(name, ii[s], pp[s]) for s in SPL}, "clean": get(name, ii["test"], np.zeros(len(ii["test"]), bool))}
            y2 = {**y, "clean": y["test"]}
            Xb = feats("dino_masked")
            arms = {"a_biomedclip_mask_cmc": (feats("bmc_masked"), A, CA.CMC_MODES), "b_dino518_mask_cmc": (Xb, A, CA.CMC_MODES),
                    "mask_alone_dino518": (Xb, A[:, :0], (None,)), "erm_dino518": (feats("dino_plain"), A[:, :0], (None,))}
            er = fit_difference_subspace(Xb["train"], get("dino_insert", ii["train"], pp["train"]), energy=0.90, max_k=64, seed=0)
            arms["c_umte"] = ({s: er(x) for s, x in Xb.items()}, A[:, :0], (None,))
            fd = L / "armd" / f"{v}_split{k}" / "seed1234" / "features.npz"
            if fd.exists():
                F = np.load(fd); arms["d_effb0_mask_cmc"] = ({s: F[s] for s in SPL}, A, CA.CMC_MODES)
            for name, (Xs, AA, modes) in arms.items():
                dec, info, _ = _select({s: Xs[s] for s in SPL}, y, AA, modes)   # selection on val only; returns test scores
                rows.append({"variant": v, "split": k, "arm": name, "test": "test", "auroc": float(roc_auc_score(y["test"], dec)), **info})
                scores.append(pd.DataFrame({"variant": v, "split": k, "method": name, "test": "test", "image": ii["test"], "label": y["test"], "score": dec}))
            print(v, k, {r["arm"]: round(r["auroc"], 3) for r in rows if r["variant"] == v and r["split"] == k}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "arms_location_heads.csv", index=False)
    pd.concat(scores).to_csv(RES / "arms_location_scores.csv.gz", index=False)
    print(R.groupby(["variant", "arm"]).auroc.mean().round(4))


if __name__ == "__main__":
    {"build": build, "embed": embed, "armd": armd, "run": run, "heads": heads}[sys.argv[1]]()
