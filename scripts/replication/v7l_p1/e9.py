"""E9 — annotation budget, mask quality at inference, calibration and cost (descriptive; PREREGISTRATION_V7L_P1.md, Part 2).
  budget   R7 and R5 on E1 (three ISIC flags) and E2 (disc + three ISIC flags, both positions, training-environment validation) with the
           flags kept for nested random 5 / 10 / 25 / 50 % of training images (flags of the rest = 0 = unknown); three draws (seeds 0-2),
           nested within a draw (one permutation per seed and split), the same draws for both arms; 100 % = the E1 / E2 fits (deterministic).
  maskfeat E2 test images (reversed environment, disc where present) re-encoded with the lesion mask eroded / dilated by 10 % of the
           lesion's equivalent diameter (masks224 scale, elliptical kernel); v7 features only.
  mask     R7 (disc + flags) and R2 refitted exactly as in E2 (deterministic: identical to E2's fits), scored on the perturbed test
           masks; change in inside / outside reversed AUROC.
  calib    Brier score and ECE (15 equal-width bins on the top-class / positive-class probability) for R0, R5, R7 on E1 and E2; feature-
           extraction time per image and peak GPU memory from timing.jsonl.
    python e9.py budget | maskfeat | mask | calib"""
import json, sys
import numpy as np, pandas as pd
import common as C, boot
from e2 import fit2
from wtss.synthetic import presence_vector

FRACS = (0.05, 0.10, 0.25, 0.50)


def keep_mask(n, frac, seed, split):
    perm = np.random.default_rng([seed, int(split[2:])]).permutation(n); k = int(np.ceil(frac * n)); m = np.zeros(n, bool); m[perm[:k]] = True; return m


def e2_sets(df, fo, k, feas, fpos, Lp, V7, D, v, Aall):
    Yb = df.binary_label.to_numpy().astype(int); names = df.image.to_numpy()
    idx = {s: i[feas[i]] for s, i in C.split_idx(df, fo, f"rs{k}").items()}; y = {s: Yb[i] for s, i in idx.items()}
    pres = {"train": presence_vector(names[idx["train"]], y["train"], 0, "train_corr"), "val": presence_vector(names[idx["val"]], y["val"], 0, "train_corr"),
            "test": presence_vector(names[idx["test"]], y["test"], 0, "test_rev")}
    dl, dv = D[v]
    def feat(i, p):
        Xl, Xv = Lp[i].copy(), V7[i].copy(); j = fpos[i[p]]; Xl[p] = dl[j]; Xv[p] = dv[j]; return Xl, Xv
    F = {s: feat(idx[s], pres[s]) for s in ("train", "val", "test")}
    return idx, y, pres, {s: f[0] for s, f in F.items()}, {s: f[1] for s, f in F.items()}


def load_e2():
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); tab = pd.read_csv(C.FE / "disc_table.csv"); feas = tab.feasible.to_numpy()
    fpos = -np.ones(len(df), int); fpos[feas] = np.arange(feas.sum())
    Lp = np.load(C.FE / "lp.npy").astype(np.float32); V7 = np.load(C.FE / "v7.npy").astype(np.float32)
    D = {v: (np.load(C.FE / f"disc_{v}_lp.npy").astype(np.float32), np.load(C.FE / f"disc_{v}_v7.npy").astype(np.float32)) for v in ("outside", "inside")}
    return df, fo, Aall, feas, fpos, Lp, V7, D


def budget1():
    """E1 part of the annotation budget -> e9_budget_runs_e1.csv."""
    import armv7, armv7l
    df = C.load_df(); fo = C.fold_ids(df); Aall, _ = C.flags(df); Y = df.label.to_numpy(); V7 = np.load(C.FE / "v7.npy").astype(np.float32); rows = []; sc = []
    for k in range(5):
        idx = C.split_idx(df, fo, f"rs{k}"); y = {s: Y[i] for s, i in idx.items()}; X = {s: V7[i] for s, i in idx.items()}; At = Aall[idx["train"]]
        for seed in range(3):
            for f in FRACS:
                A = At * keep_mask(len(At), f, seed, f"rs{k}")[:, None]
                for arm, fn in (("R5", armv7.fit), ("R7", armv7l.fit)):
                    P, ch = fn(X, y, A); m = boot.point(y["test"], P["test"])
                    rows.append({"experiment": "E1", "split": f"rs{k}", "seed": seed, "frac": f, "arm": arm, "C": ch["C"], "mode": ch.get("cmc", ch.get("eraser")),
                                 "flags_used": len(ch["flags_used"]), **{x: m[x] for x in ("wf1", "bacc", "auroc_w", "aupr_w")}})
                print("E1", k, seed, f, flush=True)
    pd.DataFrame(rows).to_csv(C.RES / "e9_budget_runs_e1.csv", index=False)


def budget2():
    """E2 part of the annotation budget -> e9_budget_runs_e2.csv."""
    rows = []
    df_, fo_, Aall_, feas, fpos, Lp, V7_, D = load_e2()
    for v in ("inside", "outside"):
        for k in range(5):
            idx, y, pres, Xl, Xv = e2_sets(df_, fo_, k, feas, fpos, Lp, V7_, D, v, Aall_)
            for seed in range(3):
                for f in FRACS:
                    keep = keep_mask(len(idx["train"]), f, seed, f"rs{k}"); p_known = pres["train"] & keep
                    for arm in ("R5_df", "R7_df"):
                        P, ch = fit2(arm, Xl, Xv, y, p_known, Aall_[idx["train"]] * keep[:, None]); m = boot.point(y["test"], P["test"])
                        rows.append({"experiment": f"E2_{v}", "split": f"rs{k}", "seed": seed, "frac": f, "arm": arm, "C": ch["C"], "mode": ch["mode"],
                                     "flags_used": len(ch["flags_used"]), **{x: m[x] for x in ("auroc", "bacc", "wf1")}})
                    print("E2", v, k, seed, f, flush=True)
    pd.DataFrame(rows).to_csv(C.RES / "e9_budget_runs_e2.csv", index=False)


def budget_summary():
    R = pd.concat([pd.read_csv(C.RES / "e9_budget_runs_e1.csv"), pd.read_csv(C.RES / "e9_budget_runs_e2.csv")]); R.to_csv(C.RES / "e9_budget_runs.csv", index=False)
    # 100 % rows from E1 / E2 (same deterministic fits)
    e1 = pd.read_csv(C.RES / "e1_per_fold.csv"); e1 = e1[e1.arm.isin(["R5", "R7"]) & (e1.split != "released")]
    e2 = pd.read_csv(C.RES / "e2_scores.csv.gz"); e2 = e2[(e2.validation == "train_env") & e2.arm.isin(["R5_df", "R7_df"])]
    full = [{"experiment": "E1", "frac": 1.0, "arm": r.arm, "wf1": r.wf1, "bacc": r.bacc, "auroc_w": r.auroc_w} for r in e1.itertuples()]
    for (v, sp, a), g in e2.groupby(["position", "split", "arm"]):
        m = boot.point(g.label.to_numpy(), np.c_[1 - g.p_reversed, g.p_reversed]); full.append({"experiment": f"E2_{v}", "frac": 1.0, "arm": a, "auroc": m["auroc"]})
    S = pd.concat([R, pd.DataFrame(full)]).groupby(["experiment", "arm", "frac"])[["wf1", "bacc", "auroc_w", "auroc"]].mean().reset_index()
    S.to_csv(C.RES / "e9_budget_summary.csv", index=False); print(S.round(4).to_string(), flush=True)


def perturb(m, sign):
    import cv2
    a = float(m.sum()); r = max(1, int(round(0.1 * np.sqrt(4 * a / np.pi))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = (cv2.erode if sign < 0 else cv2.dilate)(m.astype(np.uint8), k)
    return out if out.sum() else m.astype(np.uint8)


def maskfeat():
    import feats as FT
    df = C.load_df(); fo = C.fold_ids(df); tab = pd.read_csv(C.FE / "disc_table.csv"); M = dict(np.load(C.W / "masks224.npz"))
    feas = tab.feasible.to_numpy(); Yb = df.binary_label.to_numpy().astype(int); names = df.image.to_numpy(); rec = []
    for k in range(5):
        i = C.split_idx(df, fo, f"rs{k}")["test"]; i = i[feas[i]]; p = presence_vector(names[i], Yb[i], 0, "test_rev"); rec += [(n, bool(q)) for n, q in zip(names[i], p)]
    T = pd.DataFrame(rec, columns=["image", "present"]).merge(tab, on="image"); T.to_csv(C.FE / "e9_mask_table.csv", index=False)
    for sign, tag in ((-1, "eroded"), (1, "dilated")):
        Mp = {n: perturb(M[n], sign) for n in T.image}
        for v, (cx, cy) in (("outside", ("ox", "oy")), ("inside", ("ix", "iy"))):
            place = {n: ((x, y) if pr else None) for n, pr, x, y in zip(T.image, T.present, T[cx], T[cy])}
            _, V = FT.run(T.image, "v7", M=Mp, place=_Place(place), tag=f"{tag}_{v}"); np.save(C.FE / f"e9_{tag}_{v}_v7.npy", V.astype(np.float16))
    print("E9_MASKFEAT_DONE", flush=True)


class _Place(dict):
    """feats.DS draws the disc when a placement exists; images without the disc are loaded clean."""
    def __contains__(self, n): return dict.get(self, n) is not None


def mask():
    df, fo, Aall, feas, fpos, Lp, V7, D = load_e2(); T = pd.read_csv(C.FE / "e9_mask_table.csv"); tpos = {n: j for j, n in enumerate(T.image)}; rows = []
    for v in ("inside", "outside"):
        Pp = {tag: np.load(C.FE / f"e9_{tag}_{v}_v7.npy").astype(np.float32) for tag in ("eroded", "dilated")}
        for k in range(5):
            idx, y, pres, Xl, Xv = e2_sets(df, fo, k, feas, fpos, Lp, V7, D, v, Aall); names = df.image.to_numpy()[idx["test"]]
            for tag in Pp: Xv[tag] = Pp[tag][[tpos[n] for n in names]]; Xl[tag] = Xl["test"]
            for arm in ("R7_df", "R2"):
                P, ch = fit2(arm, Xl, Xv, y, pres["train"], Aall[idx["train"]])
                for s in ("test", "eroded", "dilated"):
                    rows.append({"position": v, "split": f"rs{k}", "arm": arm, "mask": {"test": "original"}.get(s, s), "auroc": boot.point(y["test"], P[s])["auroc"]})
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e9_mask_runs.csv", index=False)
    S = R.groupby(["position", "arm", "mask"]).auroc.mean().unstack("mask"); S["eroded_change"] = S.eroded - S.original; S["dilated_change"] = S.dilated - S.original
    S.reset_index().to_csv(C.RES / "e9_mask_summary.csv", index=False); print(S.round(4).to_string(), flush=True)


def ece(conf, correct, bins=15):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def calib():
    rows = []; S = pd.read_csv(C.RES / "e1_scores.csv.gz"); pc = [f"p{c}" for c in range(C.K)]
    for (sp, arm), g in S[S.arm.isin(["R0", "R5", "R7"])].groupby(["split", "arm"]):
        P = g[pc].to_numpy(); y = g.label.to_numpy(); Yh = np.eye(C.K)[y]
        rows.append({"experiment": "E1", "split": sp, "arm": arm, "brier": float(((P - Yh) ** 2).sum(1).mean()), "ece15": ece(P.max(1), (P.argmax(1) == y).astype(float))})
    E = pd.read_csv(C.RES / "e2_scores.csv.gz"); E = E[(E.validation == "train_env") & E.arm.isin(["R0", "R5_df", "R7_df"])]
    for (v, sp, arm), g in E.groupby(["position", "split", "arm"]):
        for col, t in (("p_reversed", "reversed"), ("p_clean", "clean")):
            p = g[col].to_numpy(); y = g.label.to_numpy()
            rows.append({"experiment": f"E2_{v}_{t}", "split": sp, "arm": arm, "brier": float(((p - y) ** 2).mean()),
                         "ece15": ece(np.maximum(p, 1 - p), ((p > 0.5) == y).astype(float))})
    R = pd.DataFrame(rows); R.to_csv(C.RES / "e9_calibration_runs.csv", index=False)
    Sm = R[R.split != "released"].groupby(["experiment", "arm"])[["brier", "ece15"]].mean().reset_index(); Sm.to_csv(C.RES / "e9_calibration.csv", index=False)
    T = [json.loads(l) for l in open(C.FE / "timing.jsonl")]; pd.DataFrame(T).to_csv(C.RES / "e9_cost.csv", index=False)
    print(Sm.round(4).to_string(), "\n", pd.DataFrame(T).round(4).to_string(), flush=True)


if __name__ == "__main__":
    {"budget1": budget1, "budget2": budget2, "budget_summary": budget_summary, "maskfeat": maskfeat, "mask": mask, "calib": calib}[sys.argv[1]]()
