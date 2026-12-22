"""A74 (LOC-CONF-20261222-v1) shared code: registered constants, exclusions, groups, folds, images, sets, selection, analysis.
Registration of record: docs/extensions/loc_confirm_20261222/PROTOCOL.md.  Project code is reused, never copied; every imported project
module is checked against its expected file (several folders hold a common.py / run.py / evaluate.py)."""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]; REP = ROOT / "scripts/replication"; EXT = REP / "extensions/a7_a8_pad"
PRIV = Path(os.environ.get("LC_PRIV", "/workspace/data/extensions/loc_confirm_20261222"))
RES = ROOT / "results/extensions/loc_confirm_20261222"; DOC = ROOT / "docs/extensions/loc_confirm_20261222"; BRANCH = "claude/festive-bohr-95evo5"
DATASETS = ("HIBA", "MSKCC"); POS = ("inside", "outside"); SEED = 20261222; K_FOLDS = 5; D224 = 27; MAXSIDE = 1024
N_BOOT = 10_000; MIN_VALID = 9_900; K_FAMILY = 2; MIN_MEL = 15; MAX_TYPE_MISSING = 0.20
ALPHAS = (0.5, 1.0); CS = (0.3, 1.0, 3.0, 10.0, 30.0)
EXPECT = {"HIBA": {"rows": 1635, "isic2018_t12": 0, "isic2019": 0}, "MSKCC": {"rows": 8984, "isic2018_t12": 1726, "isic2019": 1907}}
FILES = {"core": EXT / "core.py", "run": EXT / "run.py", "data": EXT / "data.py", "stages": EXT / "stages.py", "p4": EXT / "p4.py",
         "ablate": REP / "final/ablate.py", "vf": REP / "final/vf.py", "vfpd": REP / "final/vfpd.py", "s3prep": REP / "final/s3prep.py", "pdfeat": REP / "final/pdfeat.py",
         "boot": REP / "v7l_p1/boot.py", "common": REP / "v7l_p1/common.py", "probe": REP / "v11/probe.py", "v8feats": REP / "v8/v8feats.py", "v8dev": REP / "v8/v8dev.py",
         "v17feat": REP / "v17/v17feat.py", "armv3": REP / "arm_v3/armv3.py", "evaluate": REP / "p27_padufes/evaluate.py",
         "wtss.synthetic": ROOT / "src/wtss/synthetic.py", "wtss.utils": ROOT / "src/wtss/utils.py"}


def check_modules(*names):
    """Every project module already imported (and every one named) must come from its expected file."""
    for n in names:
        if n not in sys.modules: raise ImportError(f"{n} was not imported")
    for n, f in FILES.items():
        m = sys.modules.get(n)
        if m is not None and Path(m.__file__).resolve() != f.resolve(): raise ImportError(f"{n} came from {m.__file__}, expected {f}")


def cpu_mods():
    """The fitting / scoring modules on the CPU (float64, CUDA hidden)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for p in (REP / "v11", EXT):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    import torch, core, run, data, stages                                  # noqa: F401
    data.cpu_leace(); core.assert_cpu()
    import types, ablate, boot, common, probe, vf, p4, wtss.synthetic      # noqa: F401
    check_modules("core", "run", "data", "stages", "p4", "ablate", "boot", "common", "probe", "vf", "wtss.synthetic")
    return types.SimpleNamespace(X=core, St=stages, A=ablate, boot=boot, VF=vf, p4=p4, torch=torch)


# ------------------------------------------------------------------ hashes
def sha_file(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def sha_text(lines): return hashlib.sha256("\n".join(map(str, lines)).encode()).hexdigest()


def sha_array(a): a = np.ascontiguousarray(a); return hashlib.sha1(str((a.shape, a.dtype)).encode() + a.tobytes()).hexdigest()


# ------------------------------------------------------------------ section 2: exclusions (label-free but for copies with different labels), groups, folds
def isic_id(names): return pd.Series(list(names), dtype=str).str.extract(r"(ISIC_\d{7})")[0]


def overlap_counts(names, t12, i19):
    i = isic_id(names); return {"isic2018_t12": int(i.isin(t12).sum()), "isic2019": int(i.isin(i19).sum())}


def merge_groups(group, sha):
    """Union of the groups that share a byte-identical file.  Returns the merged group label per row (smallest member name)."""
    par = {g: g for g in group}
    def root(g):
        while par[g] != g: par[g] = par[par[g]]; g = par[g]
        return g
    first = {}
    for g, s in zip(group, sha):
        a, b = root(g), root(first.setdefault(s, g))
        if a != b: par[max(a, b)] = min(a, b)
    return np.array([root(g) for g in group], dtype=object)


def exclude(t, t12, i19):
    """t: image, y, group, image_type, sha256 (table order).  Applies the registered exclusions in order; returns (kept rows, count rows, image_type counts).
    Raises ValueError if image_type is missing for more than 20 % (the dataset stops)."""
    cnt = []; add = lambda step, d: cnt.append({"step": step, "images": len(d), "melanoma": int(d.y.sum()), "groups": int(d.group.nunique())})
    add("released", t); miss = float(t.image_type.isna().mean()); types_ = t.image_type.fillna("(missing)").value_counts().to_dict()
    if miss > MAX_TYPE_MISSING: raise ValueError(f"image_type missing for {miss:.1%}")
    d = t.copy(); d["group"] = merge_groups(d.group.tolist(), d.sha256.tolist())           # copies link patients even if one copy is excluded below
    add("groups sharing a byte-identical file merged", d)
    d = d[d.image_type.astype("string").str.strip().str.lower().eq("dermoscopic").fillna(False)]; add("1 image_type dermoscopic", d)
    i = isic_id(d.image).to_numpy(); d = d[~(pd.Series(i).isin(t12) | pd.Series(i).isin(i19)).to_numpy()]; add("2 not in ISIC 2018 Task 1/2 or ISIC 2019", d)
    conflict = d.groupby("sha256").y.transform("nunique") > 1; d = d[~conflict]; add("3a copies with different labels dropped", d)
    keep = d.sort_values("image", kind="stable").drop_duplicates("sha256").image; d = d[d.image.isin(set(keep))]; add("3b byte-identical copies dropped (first by image ID kept)", d)
    return d.reset_index(drop=True), cnt, types_


def merge_lesions(group, lesion):
    """Addendum 1: groups that share a lesion ID are merged (transitively).  Images without a lesion ID link nothing."""
    les = pd.Series(list(lesion), dtype=object); key = [f"row{i}" if pd.isna(v) else f"lesion:{v}" for i, v in enumerate(les)]; return merge_groups(list(group), key)


def crossing(d):
    """d: image, group, fold, lesion_id.  Lesion IDs whose images fall in more than one group / fold, with their image counts."""
    g = d[d.lesion_id.notna()].groupby("lesion_id"); a = g.agg(n=("image", "size"), g=("group", "nunique"), f=("fold", "nunique"))
    return {"images_with_lesion_id": int(d.lesion_id.notna().sum()), "lesion_ids": len(a), "lesion_ids_in_more_than_one_group": int((a.g > 1).sum()), "their_images": int(a.n[a.g > 1].sum()),
            "lesion_ids_in_more_than_one_fold": int((a.f > 1).sum()), "images_of_those": int(a.n[a.f > 1].sum())}


def make_folds(y, group):
    from sklearn.model_selection import StratifiedGroupKFold
    f = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(K_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, group)): f[te] = k
    assert (f >= 0).all(); return f


def split_rows(fold, k):
    v = (k + 1) % K_FOLDS; return {"train": np.flatnonzero((fold != k) & (fold != v)), "val": np.flatnonzero(fold == v), "test": np.flatnonzero(fold == k)}


def assert_separate(fold, group):
    for k in range(K_FOLDS):
        r = split_rows(fold, k); g = {s: set(np.asarray(group)[i]) for s, i in r.items()}
        if g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"]: raise AssertionError(f"a patient group crosses roles in fold {k}")


def support(d):
    """Melanoma images per test fold among the feasible rows; ok if every fold has at least 15."""
    f = d[d.feasible]; n = [int(((f.fold == k) & (f.y == 1)).sum()) for k in range(K_FOLDS)]; return n, min(n) >= MIN_MEL


# ------------------------------------------------------------------ section 3: one image path, placement, renders
def clean_image(path):
    """RGB; only if the longer side exceeds 1,024 px, one LANCZOS downscale to 1,024."""
    with Image.open(path) as im:
        im = im.convert("RGB"); w, h = im.size; m = max(w, h)
        if m > MAXSIDE: im = im.resize((max(1, round(w * MAXSIDE / m)), max(1, round(h * MAXSIDE / m))), Image.LANCZOS)
        return np.asarray(im).copy()


def place(mask, image_id):
    """(record, feasible).  An all-ones mask is P27.masks' stand-in for an empty mask: ineligible here (no full-frame fallback)."""
    from wtss.synthetic import find_best_placements_for_mask
    m = (np.asarray(mask) > 0).astype(np.uint8); assert m.shape == (224, 224); empty = bool(m.all() or not m.any())
    p = find_best_placements_for_mask(m, image_id, [0.0, 1.0], D224, D224); o, i = p["0.00"], p["1.00"]
    ok = (not empty) and o["achieved"] <= 0.02 and i["achieved"] >= 0.95
    return {"ox": o["x"], "oy": o["y"], "ix": i["x"], "iy": i["y"], "ach_out": o["achieved"], "ach_in": i["achieved"], "empty_mask": empty}, bool(ok)


def xy_of(r, v): return (int(r.ox), int(r.oy)) if v.endswith("outside") else (int(r.ix), int(r.iy))


VERSIONS = ("clean", "inside", "outside", "neutral_inside", "neutral_outside")


def version(a, xy, v, render, render_disc, mean_rgb):
    """The array of one version, always drawn on the same clean array."""
    if v == "clean": return a
    return render_disc(a, xy, mean_rgb) if v.startswith("neutral") else render(a, xy)


# ------------------------------------------------------------------ sets for the classifiers
class Feats:
    """Private features of one dataset, rows = feasible images in table order.  W: (n, 4, 1024) per version; M: (n, 2048) masked view."""
    def __init__(self, W, M, d):
        self.W, self.M, self.d = W, M, d.reset_index(drop=True); self.y = self.d.y.to_numpy().astype(int); self.fold = self.d.fold.to_numpy()
        self.ids = self.d.image.to_numpy().astype(str); self.group = self.d.group.to_numpy().astype(str)
        self.corr = self.d.pres_corr.to_numpy().astype(bool); self.rev = self.d.pres_rev.to_numpy().astype(bool)
        assert all(len(a) == len(self.d) for a in list(W.values()) + [M[v] for v in ("clean",) + POS])

    def w(self, v, rows): F = self.W[v][np.asarray(rows, int)].astype(np.float64); return [F[:, j] for j in range(4)]

    def masked(self, v, rows, pres=None):
        """Masked view of rows; rows[pres] take version v, the others stay clean.  Returned as ablate.Arm's block list (A1 reads block 5)."""
        rows = np.asarray(rows, int); X = self.M["clean"][rows].astype(np.float64)
        if v != "clean":
            pres = np.asarray(pres, bool); assert pres.shape == rows.shape
            if pres.any(): X[pres] = self.M[v][rows[pres]]
        assert np.isfinite(X).all(); return [None] * 4 + [X]


def raw_split(F, k, with_test):
    """Fold k in the a8_raw_splits format; no natural flags.  with_test=False: the test rows are not handed over at all (selection)."""
    r = split_rows(F.fold, k); te = r["test"] if with_test else np.zeros(0, int)
    return dict(split=f"fold{k}", tr=r["train"], va=r["val"], te=te, y=F.y, ids=F.ids, groups=F.group, nat=np.zeros((len(F.y), 0), int),
                clean=lambda q: F.w("clean", q), disc=lambda q, v: F.w(v, q), pres_tr=F.corr[r["train"]], pres_va=F.corr[r["val"]], pres_te=F.rev[te])


def fit_a1(m, F, k, v, alpha, C):
    r = split_rows(F.fold, k)["train"]; return m.A.Arm("A1", alpha, C).fit(F.masked(v, r, F.corr[r]), F.y[r])


def select_a1(m, F, k, v):
    """A1 trained with the disc at v: validation AUROC at its own position; ties -> smaller alpha, then smaller C; grid-failure rule."""
    va = split_rows(F.fold, k)["val"]; B = F.masked(v, va, F.corr[va]); sc, fails, diag, models = {}, {}, {}, {}
    for a in ALPHAS:
        for c in CS:
            h = fit_a1(m, F, k, v, a, c); sc[(a, c)] = m.VF.score("auroc", F.y[va], h.predict_proba(B)); mf = m.X.material_failure(h); models[(a, c)] = h
            diag[f"{a}|{c}"] = {"val": sc[(a, c)], **m.X.fit_message(h), "material_failure": mf}
            if mf: fails[(a, c)] = mf
    key, status, guard = m.X.guarded_select(sc, fails)
    out = {"alpha": None, "C": None, "status": status, "n_tried": len(sc), "n_failed_candidates": len(fails), "guard_fired": guard,
           "failed": [{"alpha": a, "C": c, "reason": s} for (a, c), s in fails.items()]}
    if key is not None: out.update(alpha=key[0], C=key[1], val_auroc=sc[key], weights_sha1=sha_array(models[key].m.weights))
    return out, diag


def fit_t(m, F, k, arm, C, lam, with_test=False):
    S = m.St.a8_sets("loc_confirm", raw=[raw_split(F, k, with_test)])[0]; h, tf, val = m.St.fit8(arm, S, C, lam); return S, h, tf, val


def select_t(m, F, k, arm):
    S = m.St.a8_sets("loc_confirm", raw=[raw_split(F, k, False)])[0]; assert all(len(t[1]) == 0 for t in S["test"].values())
    c, diag = m.St.select8(S, arm)
    if c["C"] is not None: h, _, _ = m.St.fit8(arm, S, c["C"], c["lambda"]); c["weights_sha1"] = sha_array(h.W); c["erased_flags"] = list(map(int, h.used))
    return c, diag


# ------------------------------------------------------------------ section 5: analysis (saved predictions only)
CLF = ("A1-in", "A1-out", "T4", "T0")


def losses(auc):
    """auc {(classifier, test version): value or array} -> losses, H1 interaction, H2 contrast (all = outside minus inside)."""
    L = {c: auc[(c, "outside")] - auc[(c, "inside")] for c in CLF if (c, "outside") in auc}
    out = {f"loss {c}": v for c, v in L.items()}; out["I"] = L["A1-in"] - L["A1-out"]
    if "T4" in L: out["H2"] = L["A1-in"] - L["T4"]
    return out


def analyse(boot, P, folds, n=N_BOOT):
    """P {(classifier, version): [per-fold (n_k x 2) probabilities]}, folds [(y, group)].  Point = mean of fold AUROCs; one FoldBoot (patient
    groups within folds) shared by every classifier and position; a draw with a single-class fold is undefined (NaN)."""
    FB = boot.FoldBoot(folds, B=n, seed=SEED); ren = {"auroc": "auroc", "bacc": "bacc", "recall_1": "sensitivity", "recall_0": "specificity"}
    pt, D, pf = {}, {}, {}
    for key, probs in P.items():
        per = [boot.point(y, p) for (y, _), p in zip(folds, probs)]; dist = FB.dist(probs); bad = ~np.isfinite(dist["auroc"])
        for a, b in ren.items():
            pt[(b,) + key] = float(np.mean([q[a] for q in per])); pf[(b,) + key] = [q[a] for q in per]; z = np.array(dist[a], float); z[bad] = np.nan; D[(b,) + key] = z
    au = lambda S: {k[1:]: v for k, v in S.items() if k[0] == "auroc"}
    fp = [losses({k: v[j] for k, v in au(pf).items()}) for j in range(len(folds))]
    return {"point": pt, "draws": D, "per_fold": pf, "contrast": losses(au(pt)), "contrast_draws": losses(au(D)), "contrast_per_fold": fp}


def interval(d, level):
    d = np.asarray(d, float); u = d[np.isfinite(d)]; q = (100 - level) / 2
    return (float(np.percentile(u, q)), float(np.percentile(u, 100 - q)), len(u)) if len(u) else (np.nan, np.nan, 0)


LEVEL_FAMILY = 100 * (1 - 0.05 / K_FAMILY)                                 # 97.5 %; k is never reduced


def verdict(draws, min_valid=MIN_VALID):
    lo, hi, n = interval(draws, LEVEL_FAMILY); return {"lo": lo, "hi": hi, "n_valid": n, "verdict": "no verdict" if n < min_valid else "pass" if lo > 0 else "fail"}


def overall_wording(h1):
    """h1 {dataset: 'pass' | anything else}; the registered wording."""
    ok = [d for d in DATASETS if h1.get(d) == "pass"]; no = [d for d in DATASETS if d not in ok]
    if len(ok) == 2: return "the interaction was confirmed in two further cohorts"
    if len(ok) == 1: return f"confirmed in one of two (confirmed: {ok[0]}; not confirmed: {no[0]})"
    return "not confirmed"


def feature_hashes(ds):
    d = PRIV / ds; return {f.relative_to(d).as_posix(): sha_file(f) for f in sorted((d / "pd").glob("*.npz")) + sorted((d / "feats").glob("*.npy"))}


def load_feats(ds, neutral=False):
    """neutral=False (selection) never opens the neutral features, which exist only for marked test images."""
    d = pd.read_csv(PRIV / ds / "table.csv", dtype={"group": str, "image": str}); d = d[d.feasible].reset_index(drop=True); W, M = {}, {}
    for v in ("clean",) + POS:
        z = np.load(PRIV / ds / f"pd/{ds}_{v}.npz", allow_pickle=False); assert (z["keys"].astype(str) == d.image.to_numpy().astype(str)).all(); W[v] = z["F"]
        nm = pd.read_csv(PRIV / ds / f"feats/{ds}_{v}_names.csv", dtype=str).name.to_numpy(); assert (nm == d.image.to_numpy()).all(); M[v] = np.load(PRIV / ds / f"feats/{ds}_{v}_pd_masked.npy")
    if neutral:
        r = np.flatnonzero(d.pres_rev.to_numpy().astype(bool))
        for v in ("neutral_inside", "neutral_outside"):
            nm = pd.read_csv(PRIV / ds / f"feats/{ds}_{v}_names.csv", dtype=str).name.to_numpy(); assert (nm == d.image.to_numpy()[r]).all()
            a = np.load(PRIV / ds / f"feats/{ds}_{v}_pd_masked.npy"); full = np.full((len(d), a.shape[1]), np.nan, np.float32); full[r] = a; M[v] = full
    return Feats(W, M, d)
