"""A85 (docs/extensions/external_benchmark_20261224/PROTOCOL.md): shared code.
Reused unchanged: A84's classifiers (cm.fit_arm for T5 = version V3 and T4, cm.balanced, cm.choose, cm.pack, cm.predict), A83's reweighting (fc.rw_all, fc.solve), A77's split tables, A78's ViT-B/16 blocks.
New: the two encoders behind one interface, N0 and RW-all scored with the balanced validation AUROC, the test lists (without labels before the freeze), the perceptual hash, the statistics."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "combined_method")); import cm, cm_sets as Q
assert Path(cm.__file__).resolve() == EXT / "combined_method/cm.py"
lc, N, L, ROOT = cm.lc, cm.N, cm.fc, cm.ROOT; BRANCH = cm.BRANCH; POS, VIEWS = lc.POS, cm.VIEWS
DOC = ROOT / "docs/extensions/external_benchmark_20261224"; RES = ROOT / "results/extensions/external_benchmark_20261224"; PRED = ROOT / "results/predictions/A85_external_benchmark"; PRIV = Path(os.environ.get("EB_PRIV", "/workspace/data/external_benchmark"))
BIAS, SPLIT = "0", 1; ENCODERS = {"PD": 1024, "VIT": 768}; ARMS = {"T5": "V3", "T4": "T4", "RW-all": None, "N0": None}; NAMES = {"PD": "PanDerm-L", "VIT": "ViT-B/16 (ImageNet)"}
LISTS = Path(os.environ.get("EB_LISTS", "/workspace/data/natural19/traps/datasets")); D7 = Path("/workspace/data/derm7pt/kaggle/x/release_v0/images"); PH2 = Path("/workspace/data/ph2")
#                 list file, image column, bootstrap unit, images named in the benchmark
COLL = {"Derm7pt-D": ("edraAtlas/atlas-dermato-all.csv", "image", "case", 872), "Derm7pt-C": ("edraAtlas/atlas-clinical-all.csv", "image", "case", 839), "PAD": ("pad-ufes/padufes-test-wocarc.csv", "img_id", "patient_id", 531), "PH2": ("ph2images/ph2.csv", "image", None, 200)}
PUBLISHED = {"ERM": (81.42, 69.81, 77.96, 91.50, 80.17), "DRO": (82.55, 72.86, 80.02, 84.97, 80.10), "MMLD": (79.60, 69.00, 88.80, 81.30, 79.68), "DoPrompt": (82.38, 71.61, 83.81, 91.33, 82.06), "SelfReg": (82.49, 74.82, 79.93, 91.03, 82.07), "EPVT": (83.25, 74.52, 87.41, 92.53, 84.43), "PLDG": (83.69, 72.03, 89.92, 89.09, 83.68), "APDG": (83.89, 78.34, 87.55, 93.28, 85.77)}
BEST = 0.8577; LEVEL = 97.5; N_BOOT, MIN_VALID, SEED = 10_000, 9_900, 20261224; HAMMING = 8


# ------------------------------------------------------------------ training data
def vit_dirs(): return Path("/workspace/data/same_encoder/pd"), PRIV / "vit"


def w_files(enc):
    if enc == "PD": return Q.n19_files(True)
    a, b = vit_dirs(); return {v: [a / f"B1k_n19_{v}.npz"] + ([b / f"train_w_{v}.npz"] if v != "clean" else []) for v in VIEWS}          # A78 has every unmodified image


def with_crop(R, crop, width):
    """cm.with_crop for any width: the lesion crop's class token and mean patch token become blocks 5 and 6."""
    ids = np.asarray(R["ids"])
    def add(B, v, q): Z = np.asarray(crop(v, ids[np.asarray(q, int)]), np.float64); assert Z.shape[1] == 2 * width; return list(B) + [Z[:, :width], Z[:, width:]]
    return {**R, "clean": lambda q: add(R["clean"](q), "clean", q), "disc": lambda q, v: add(R["disc"](q, v), v, q)}


def split_sets(): D = N.split_set(BIAS, SPLIT); return {"train": D["train"], "val": D["val"], "test": D["test"].iloc[:0]}


def raw(enc, crop):
    """(training and validation rows of bias 0, split 1 in the a8_raw_splits format, artifact labels of the validation images).  The benchmark's own ISIC 2019 test part is dropped."""
    S = split_sets(); ids = set(S["train"].image) | set(S["val"].image); R = N.raw_split(S, Q.Files(w_files(enc), ids), Q.n19_feasible(True), "bias0_split1")
    d = pd.read_csv(N.TRAPS / f"val_bias_{BIAS}_{SPLIT}.csv"); d.index = N.plain(d.image); va = (d.loc[R["ids"][R["va"]], N.ARTS].to_numpy() > N.THR).astype(int); assert len(R["te"]) == 0 and len(va) == len(R["va"])
    if crop: f = Q.crops("ISIC2019", ids) if enc == "PD" else Q.Files({v: [vit_dirs()[1] / f"train_crop_{v}.npz"] for v in VIEWS}, ids).rows; R = with_crop(R, f, ENCODERS[enc])
    return R, va


# ------------------------------------------------------------------ N0 and RW-all: A83's fit, scored with A84's balanced validation AUROC
def fit_plain(m, R, weighted, nat_va):
    """Unmodified training images only.  Weights: fc.rw_all (RW-all) or 1 (N0).  C from A84's grid by the balanced validation AUROC.  Returns (scores, grid report, get) as cm.fit_arm."""
    tr, y, yv = R["tr"], R["y"], R["y"][R["va"]]; sw, wi = L.rw_all(m, R["nat"][tr], y[tr]) if weighted else (np.ones(len(tr)), None); wv, vi = cm.rake_labels(m, nat_va, yv); stats, x = m.St._feat(R["clean"](tr)); V = cm.val_sets(m, R); sc, plain, rep, fails, F = {}, {}, {}, {}, {}
    for C in cm.CS:
        h = m.X.PairHead(C); h.stats = stats; h = L.solve(m, h, x, y[tr], sw); F[(0.0, C)] = h; S = {v: (lambda z: z[:, 1] - z[:, 0])(h.features(q) @ h.W[:-1] + h.W[-1]) for v, q in V.items()}; sc[(0.0, C)], a = cm.balanced(yv, S, wv); p = {v: cm.auc(yv, q) for v, q in S.items()}; plain[(0.0, C)] = p["clean"]; mf = m.X.material_failure(h)
        rep[f"0.0|{C}"] = {"balanced": sc[(0.0, C)], "balanced_by_version": a, "plain_by_version": p, "converged": h.converged, "n_iter": h.n_iter, "message": h.message, "material_failure": mf, **h.components}
        if mf: fails[(0.0, C)] = mf
    info = {"erased": [], "training_weights": wi, "validation_weights": vi, "originals": {"train": len(tr), "train_melanoma": int(y[tr].sum()), "val": len(yv), "val_melanoma": int(yv.sum())}}
    return {"balanced": sc, "plain": plain, "fails": fails, "info": info}, rep, lambda s: cm.pack(stats, F[s].W, None, [])


# ------------------------------------------------------------------ test lists
def test_list(c):
    """image, unit of one collection, in the benchmark's order.  The label column is never read here."""
    f, i, u, n = COLL[c]; d = pd.read_csv(LISTS / f, dtype=str, usecols=[i] + ([u] if u else [])); assert len(d) == n and d[i].is_unique; return pd.DataFrame({"image": d[i], "unit": d[u].to_numpy() if u else d[i].to_numpy()})


def test_labels(c, images):
    """Only called by the scoring, after the start marker of the collection is written."""
    assert (RES / f"scored/{c}.started").exists(), "labels are read after the start marker only"; f, i, _, _ = COLL[c]; d = pd.read_csv(LISTS / f, dtype={i: str}, usecols=[i, "label"]).set_index(i).label.loc[list(images)].astype(int); assert set(d.unique()) <= {0, 1}; return d.to_numpy()


def files_of(c):
    """{image name in the list: file} for the images that exist."""
    if c.startswith("Derm7pt"): F = {p.stem.lower(): p for p in D7.rglob("*") if p.suffix.lower() == ".jpg"}; return {i: F[i.lower()] for i in test_list(c).image if i.lower() in F}
    if c == "PAD": P = Q.D / "p27_padufes/img512"; return {i: P / (Path(i).stem + ".jpg") for i in test_list(c).image if (P / (Path(i).stem + ".jpg")).exists()}
    F = {p.stem.upper(): p for p in PH2.rglob("IMD*.bmp") if p.stem[3:].isdigit()}; return {i: F[i.upper()] for i in test_list(c).image if i.upper() in F}


def loader(c): F = files_of(c); return [i for i in test_list(c).image if i in F], (lambda i: lc.clean_image(F[i]))


# ------------------------------------------------------------------ near-duplicates
def phash(a):
    """64-bit perceptual hash (32 x 32 grey, DCT, lowest 8 x 8 coefficients against their median), packed into 8 bytes."""
    from PIL import Image; from scipy.fftpack import dct
    g = np.asarray(Image.fromarray(a).convert("L").resize((32, 32), Image.LANCZOS), float); q = dct(dct(g, axis=0), axis=1)[:8, :8]; return np.packbits(q > np.median(q))


def distances(A, B): return np.bitwise_count(A[:, None, :] ^ B[None, :, :]).sum(2).astype(int)


# ------------------------------------------------------------------ statistics (from the predictions)
def draws(d, models, n=N_BOOT, seed=SEED):
    """d: image, unit, label, one column per model.  One Poisson(1) weight per unit and draw (fc.boot_weighted), the same for every model.  Returns ({model: AUROC}, {model: (n,) draws})."""
    u = dict(zip(d.image, d.unit)); w = np.ones(len(d)); return L.boot_weighted(u, {m: (d.image.tolist(), d.label.to_numpy(), d[m].to_numpy(), w) for m in models}, n=n, seed=seed)


def seed_of(c): return SEED + 101 * list(COLL).index(c)


def row(est, x, level, **k): lo, hi, n = lc.interval(x, level); return {**k, "estimate": float(est), "level": level, "lo": lo, "hi": hi, "valid_draws": n, "ok": n >= MIN_VALID}


def wording(p1, p2, n0_above):
    """p1, p2: rows with estimate, lo, ok (p1 minus the published 0.8577).  Section 5."""
    if not p1["ok"]: a = "no verdict"
    elif p1["lo"] > 0: a = "T5 exceeded the best published mean on this benchmark (published numbers, other encoder and training)" + ("; a plain classifier on the same encoder did as well" if n0_above and not p2["lo"] > 0 else "")
    else: a = "not separated from the best published mean" if p1["estimate"] > 0 else "below the best published mean"
    return a, "The method improved transfer to new collections" if p2["ok"] and p2["lo"] > 0 else "an improvement of transfer by the method was not shown"
