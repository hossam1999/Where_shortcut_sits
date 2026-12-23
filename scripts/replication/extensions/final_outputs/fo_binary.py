"""A80 Part 3: accuracy measures at two thresholds, curves, calibration, from the committed prediction files only.   python fo_binary.py run A74_HIBA | ... | write
Per split or fold the measure is computed on that test set, then averaged over splits (A75's CPT: over seeds first), as in every study's AUROC.  Intervals: percentile, 10,000 draws, with the bootstrap of the study (A74, A76: FoldBoot's group weights; A75: one multinomial weight per image; A77, A79: one Poisson weight per lesion group), shared by all classifiers of a file.
Thresholds: 0.5, and the one with the highest balanced accuracy on the classifier's own validation set (midpoints between scores; ties: closest to 0.5)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "3"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv"); N_BOOT, MIN_VALID, GRID = 10_000, 9_900, 200; BIN = RES / "binary"; WORK = DATA / "final_outputs/binary"
SETS = {"A74_HIBA": ("A74_loc_confirm/HIBA", "A74_HIBA"), "A74_MSKCC": ("A74_loc_confirm/MSKCC", "A74_MSKCC"), "A76_HIBA": ("A76_panderm_loc/HIBA", "A76_HIBA"), "A76_MSKCC": ("A76_panderm_loc/MSKCC", "A76_MSKCC"), "A75": ("A75_cpt/isic2018_traps", "A75"), "A77": ("A77_natural19/isic2019_traps", "A77"), "A79": ("A79_hair_location/main_design", "A79_main_design")}
VAL_NOTE = {"A74": "yes: disc more often on positives, as in training", "A76": "yes for P-in and P-out: disc more often on positives; P-clean and P-3v: no", "A75": "T4: yes, disc more often on melanoma. CPT: its validation set is the released one, where the training link of hair is reversed", "A77": "yes: the released validation sets carry the training link of the natural artifacts; T arms also the disc", "A79": "yes: hair on 90 % of melanomas and 10 % of the others, as in training; T4 also the disc"}


def centre(study, model): return 0.0 if study == "A75" and str(model).startswith("CPT") else 0.5                       # CPT's score is a logit difference


def best_threshold(y, s, c=0.5):
    """Highest balanced accuracy of `score > t` over midpoints between neighbouring scores; ties: closest to c."""
    y = np.asarray(y).astype(int); s = np.asarray(s, float); u, i = np.unique(s, return_inverse=True); pos = np.bincount(i, y, len(u)); neg = np.bincount(i, 1 - y, len(u)); assert pos.sum() and neg.sum()
    tp = pos.sum() - np.r_[0, np.cumsum(pos)]; tn = np.r_[0, np.cumsum(neg)]; b = (tp / pos.sum() + tn / neg.sum()) / 2; t = np.r_[u[0] - 1e-6, (u[1:] + u[:-1]) / 2, u[-1] + 1e-6]; k = np.flatnonzero(b >= b.max() - 1e-12); j = k[np.abs(t[k] - c).argmin()]; return float(t[j]), float(b[j])


def ratios(tp, fn, tn, fp):
    """The six measures; an undefined one is NaN."""
    d = lambda a, b: np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0); se, sp = d(tp, tp + fn), d(tn, tn + fp); return dict(zip(METRICS, (d(tp + tn, tp + fn + tn + fp), (se + sp) / 2, se, sp, d(tp, tp + fp), d(tn, tn + fn))))


def weights(study, key, frames):
    """Generator of blocks {split: (draws, rows)}; frames {split: (image, label, group)} of one test condition."""
    ks = sorted(frames)
    if study in ("A74", "A76"):
        sys.path[:0] = [str(EXT / "loc_confirm")]; import lc; boot = lc.cpu_mods().boot; L = [(frames[k].label.to_numpy(), ("g" + frames[k].group.astype(str).str.zfill(7)).to_numpy()) for k in ks]; W = {k: w.cpu().numpy().astype(np.float32) for k, w in zip(ks, boot.FoldBoot(L, B=N_BOOT, seed=lc.SEED).W)}
        for a in range(0, N_BOOT, 500): yield {k: W[k][a:a + 500] for k in ks}
    elif study == "A75":
        sys.path[:0] = [str(EXT / "cpt")]; import cp_score as C; ids = np.concatenate([frames[k].image for k in ks]); off = np.cumsum([0] + [len(frames[k]) for k in ks]); g = C.bench().weights(ids, N_BOOT, C.SEED); next(g)                       # its first block is the unit weight
        for w in g: yield {k: w[:, off[i]:off[i + 1]].astype(np.float32) for i, k in enumerate(ks)}
    else:
        seed = {"A77": 20261224, "A79": 20261226}[study]; units = np.unique(np.concatenate([frames[k].group for k in ks])); ix = {k: np.searchsorted(units, frames[k].group) for k in ks}; r = np.random.default_rng(seed)
        for a in range(0, N_BOOT, 250): w = r.poisson(1.0, size=(250, len(units))).astype(np.float32); yield {k: w[:, ix[k]] for k in ks}


def load(name):
    f, v = SETS[name]; d = pd.read_csv(PRED / f"{f}.csv.gz", dtype={"image": str}); q = pd.read_csv(PRED / f"validation/{v}.csv.gz", dtype={"image": str}); s = "split" if "split" in d else "fold"; d, q = d.rename(columns={s: "part"}), q.rename(columns={s: "part"})
    if name == "A75": d = d[d.test_condition == "best"].assign(test_condition="reversed test")
    if name in ("A74_HIBA", "A74_MSKCC"): d = d[~d.test_condition.str.startswith("neutral")]
    return d, q


def curve(y, s, kind):
    """ROC: sensitivity on a grid of false positive rates (linear).  PR: precision at the highest threshold that reaches each recall."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    if kind == "roc": f, t, _ = roc_curve(y, s); g = np.linspace(0, 1, GRID); return g, np.interp(g, f, t)
    p, r, _ = precision_recall_curve(y, s); p, r = p[::-1], r[::-1]; g = np.linspace(1 / GRID, 1, GRID); return g, p[1:][np.searchsorted(r[1:], g - 1e-12)]


def run(name):
    study = name[:3]; d, q = load(name); T = {}; R, C, H = [], [], []
    for (mo, tr, k), g in q.groupby(["model", "train_condition", "part"], sort=False): T[(mo, tr, k)] = best_threshold(g.label, g.score, centre(study, mo)); H.append({"label": "*", "set": name, "model": mo, "train_condition": tr, "part": k, "validation_images": g.image.nunique(), "validation_rows": len(g), "validation_positives": int(g.drop_duplicates("image").label.sum()), "threshold": T[(mo, tr, k)][0], "validation_balanced_accuracy": T[(mo, tr, k)][1], "validation_scored_on": "; ".join(sorted(g.test_condition.unique()))})
    for (te, bias), z in d.groupby(["test_condition", d.train_condition if study == "A77" else pd.Series("", index=d.index)], sort=False):
        P = {}; ref = {}
        for (mo, tr, k), g in z.groupby(["model", "train_condition", "part"], sort=False):
            g = g.reset_index(drop=True); a = ref.setdefault(k, g[[c for c in ("image", "label", "group") if c in g]]); assert (a.image == g.image).all() and (a.label == g.label).all() and g.image.is_unique; P[(mo, tr, k)] = g.score.to_numpy(float)
        ks = sorted(ref); ty = {k: ref[k].label.to_numpy().astype(bool) for k in ks}; cl = {}
        for mo, tr, _ in P: m = (mo, "mean of three seeds") if str(mo).startswith("CPT") else (mo, tr); cl.setdefault(m, set()).add((mo, tr))
        parts = {c: [k for k in ks if all((*x, k) in P for x in xs)] for c, xs in cl.items()}; hit = {(x, k, r): P[(*x, k)] > (centre(study, x[0]) if r == "0.5" else T[(*x, k)][0]) for xs in cl.values() for x in xs for k in ks if (*x, k) in P for r in ("0.5", "validation")}
        def measure(W):
            """{(classifier, rule): {metric: draws}}: mean over seeds, then over splits."""
            o = {}; pos = {k: W[k] @ ty[k].astype(np.float32) for k in ks}; neg = {k: W[k] @ (~ty[k]).astype(np.float32) for k in ks}; memo = {(x, k, r): (W[k] @ (h & ty[k]).astype(np.float32), W[k] @ (h & ~ty[k]).astype(np.float32)) for (x, k, r), h in hit.items()}
            for c, xs in cl.items():
                for r in ("0.5", "validation"):
                    v = [];
                    for k in parts[c]: s = [ratios(tp.astype(float), pos[k] - tp, neg[k] - fp, fp.astype(float)) for tp, fp in (memo[(x, k, r)] for x in sorted(xs))]; v.append({m: np.mean([q_[m] for q_ in s], 0) for m in METRICS})
                    o[(c, r)] = {m: np.mean([q_[m] for q_ in v], 0) for m in METRICS}
            return o
        pt = measure({k: np.ones((1, len(ref[k])), np.float32) for k in ks}); D = {}
        for W in weights(study, te, ref):
            for c, v in measure(W).items():
                for m, x in v.items(): D.setdefault((c, m), []).append(x)
        for (c, r), v in pt.items():
            for m in METRICS:
                b = np.concatenate(D[((c, r), m)]); b = b[np.isfinite(b)]; assert sum(map(len, D[((c, r), m)])) == N_BOOT; e = float(v[m][0]); ok = len(b) >= MIN_VALID and np.isfinite(e); R.append({"label": "*", "set": name, "model": c[0], "train_condition": c[1], "test_condition": te, "parts": len(parts[c]), "images": sum(len(ref[k]) for k in parts[c]), "positives": int(sum(ty[k].sum() for k in parts[c])), "threshold": r, "measure": m, "estimate": e, "lo95": float(np.percentile(b, 2.5)) if ok else np.nan, "hi95": float(np.percentile(b, 97.5)) if ok else np.nan, "n_valid": len(b), "validation_carries_training_link": VAL_NOTE[study]})
        for c, xs in cl.items():
            for kind in ("roc", "pr"): L = [np.mean([curve(ty[k], P[(*x, k)], kind)[1] for x in sorted(xs)], 0) for k in parts[c]]; g = curve(ty[parts[c][0]], P[(*sorted(xs)[0], parts[c][0])], kind)[0]; C.append(pd.DataFrame({"label": "*", "set": name, "model": c[0], "train_condition": c[1], "test_condition": te, "curve": kind, "x": g.round(6), "y": np.mean(L, 0).round(6)}))
        print(name, te, bias, len(cl), "classifiers", flush=True)
    WORK.mkdir(parents=True, exist_ok=True); pd.DataFrame(R).to_csv(WORK / f"measures_{name}.csv", index=False); pd.concat(C).to_csv(WORK / f"curves_{name}.csv", index=False); pd.DataFrame(H).to_csv(WORK / f"thresholds_{name}.csv", index=False); print("BINARY_DONE", name, len(R), flush=True)


def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins (sorted by score) and the bin points."""
    o = np.argsort(p, kind="stable"); B = np.array_split(o, bins); t = [{"bin": i + 1, "images": len(b), "mean_score": float(p[b].mean()), "observed_share": float(y[b].mean())} for i, b in enumerate(B)]; return float(sum(q["images"] * abs(q["mean_score"] - q["observed_share"]) for q in t) / len(y)), t


def calibration():
    """Unmodified test images; the five test folds pooled (every image is scored once)."""
    R, B = [], []
    for ds in ("HIBA", "MSKCC"):
        for name, mo in (("A74", "T4"), ("A76", "P-clean")):
            d, _ = load(f"{name}_{ds}"); d = d[(d.model == mo) & (d.test_condition == "unmodified")]; assert d.image.is_unique; y, p = d.label.to_numpy().astype(float), d.score.to_numpy(float); u, g = np.unique(d.group, return_inverse=True); e = (p - y) ** 2; s, n = np.bincount(g, e), np.bincount(g); r = np.random.default_rng(20261227); w = r.multinomial(len(u), np.full(len(u), 1 / len(u)), size=N_BOOT); b = (w @ s) / (w @ n); x, t = ece(y, p); lab = "T4" if mo == "T4" else "PanDerm probe (P-clean)"
            R.append({"label": "*", "dataset": ds, "model": lab, "images": len(d), "positives": int(y.sum()), "share_positive": float(y.mean()), "mean_score": float(p.mean()), "brier": float(e.mean()), "brier_lo95": float(np.percentile(b, 2.5)), "brier_hi95": float(np.percentile(b, 97.5)), "brier_of_constant_share": float(y.mean() * (1 - y.mean())), "ece_10_equal_count_bins": x}); B += [{"label": "*", "dataset": ds, "model": lab, **q} for q in t]
    BIN.mkdir(parents=True, exist_ok=True); pd.DataFrame(R).to_csv(BIN / "calibration.csv", index=False); pd.DataFrame(B).to_csv(BIN / "calibration_bins.csv", index=False); print(pd.DataFrame(R).round(4).to_string())


def write():
    BIN.mkdir(parents=True, exist_ok=True)
    for k in ("measures", "thresholds"): pd.concat([pd.read_csv(WORK / f"{k}_{n}.csv") for n in SETS]).to_csv(BIN / f"{k}.csv", index=False)
    d = pd.concat([pd.read_csv(WORK / f"curves_{n}.csv") for n in SETS]); assert d.groupby(["set", "model", "train_condition", "test_condition", "curve"]).size().max() <= 200; write_gz(d, BIN / "curves.csv.gz"); print("WRITTEN", {p.name: p.stat().st_size for p in BIN.iterdir()})


if __name__ == "__main__": run(sys.argv[2]) if sys.argv[1] == "run" else globals()[sys.argv[1]]()
