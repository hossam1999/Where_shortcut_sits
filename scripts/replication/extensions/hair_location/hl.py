"""A79 (docs/extensions/hair_location_20261223/PROTOCOL.md): shared code.  Hair groups, folds, the two designs, training sets for the arms.
Reuses A77's n19 (selection, packing, feature store), A74's lc (image path, placement, folds, hashes), stages.fit8 / select8 and wtss.data.isic2019 (rates, sampler, build_trap_envs)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "natural19")); import n19 as N
assert Path(N.__file__).resolve() == EXT / "natural19/n19.py"
lc = N.lc; ROOT = lc.ROOT; sys.path.insert(0, str(ROOT / "src")); from wtss.data import isic2019 as I19; from wtss.utils import stable_int
assert Path(I19.__file__).resolve() == ROOT / "src/wtss/data/isic2019.py"
DOC = ROOT / "docs/extensions/hair_location_20261223"; RES = ROOT / "results/extensions/hair_location_20261223"; BRANCH = lc.BRANCH
PRIV = Path(os.environ.get("HL_PRIV", "/workspace/data/hair_location")); OVERLAP = ROOT / "results/replication/isic2019_artifacts/artifact_overlap.csv"
FREE_MAX, HAIR_MIN, R_IN, R_OUT = 0.001, 0.005, 0.5, 0.1; AREA_CUTS = (0.05, 0.15, 0.30, 0.50); POSITIONS = ("inside", "outside"); FOLD_SEED = 20261223; DESIGN_SEED = 20261223
RATES = {"train": (0.9, 0.1), "val": (0.9, 0.1), "rev": (0.1, 0.9), "corr": (0.9, 0.1)}; EXPECT = {("free", 0): 3551, ("free", 1): 817, ("inside", 0): 4507, ("inside", 1): 1502, ("outside", 0): 2264, ("outside", 1): 293}
ARMS = ("N0", "N1", "M0", "M1", "T4"); DESIGNS = ("main", "source", "nocorner"); MIN_HAIR_MEL, MIN_REV_MEL, MIN_REV_BEN = 60, 20, 60; SEED, N_BOOT, MIN_VALID = 20261226, 10_000, 9_900
TEST_SETS = tuple(f"{e}_{t}" for e in ("rev", "corr") for t in POSITIONS) + ("clean",)
assert (I19.HAIR_FREE_MAX, I19.HAIR_MIN, I19.R_IN, I19.R_OUT) == (FREE_MAX, HAIR_MIN, R_IN, R_OUT) and I19.RATES["train_corr"] == RATES["train"] and I19.RATES["test_rev"] == RATES["rev"]


# ------------------------------------------------------------------ images and hair groups (labels only for counts and strata)
def hair_group(area, frac): return "free" if area < FREE_MAX else "inside" if area >= HAIR_MIN and frac >= R_IN else "outside" if area >= HAIR_MIN and frac < R_OUT else "unused"


def source(raw, lesion):
    """src rule of scripts/data/prepare_isic2019.py: lesion-ID prefix; _downsampled -> MSK; no prefix -> other."""
    return "MSK" if "_downsampled" in raw else "other" if pd.isna(lesion) else "".join(c for c in str(lesion).split("_")[0] if c.isalpha()) or "other"


def cohort(gt, md, ov):
    """One row per image of the three hair groups: image, raw, y, source, lesion, hair area and share, group, corner."""
    md = md.set_index("image"); d = pd.DataFrame({"raw": gt.image.astype(str), "y": gt.MEL.astype(int)}); d["image"] = N.plain(d.raw).to_numpy(); assert d.image.is_unique
    les = [md.lesion_id.get(r) for r in d.raw]; d["lesion"] = les; d["source"] = [source(r, q) for r, q in zip(d.raw, les)]; k = {q: g.set_index("image") for q, g in ov.groupby("kind")}; assert set(ov.image) <= set(d.image)
    d["hair_area"] = d.image.map(k["hairmask"].art_area).fillna(0.0); d["hair_in"] = d.image.map(k["hairmask"].frac_art_in_lesion).fillna(0.0); d["corner"] = d.image.isin(k["mvig"].index); d = d[~d.image.isin(k["inkmark"].index)]
    d["hair"] = [hair_group(a, f) for a, f in zip(d.hair_area, d.hair_in)]; return d[d.hair != "unused"].reset_index(drop=True)


def lesion_groups(d): return lc.merge_groups([i if pd.isna(q) else f"lesion:{q}" for i, q in zip(d.image, d.lesion)], d.sha256.tolist())


def folds(y, group):
    from sklearn.model_selection import StratifiedGroupKFold
    f = np.full(len(y), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=FOLD_SEED).split(np.zeros(len(y)), y, group)): f[te] = k
    assert (f >= 0).all(); return f


# ------------------------------------------------------------------ main design: source x lesion area
def strata(d, cuts=AREA_CUTS): return np.array([f"{s}|{int(b)}" for s, b in zip(d.source, np.digitize(d.area, cuts))], dtype=object)


def draw(d, rows, t, env, k, tag):
    """Maximum-size subsample inside every stratum and label of the given rows, with the hair rate of env.  Hair group t with its own free images."""
    out = []
    q = d.iloc[rows]
    for s in sorted(q.stratum.unique()):
        for y, p in ((1, RATES[env][0]), (0, RATES[env][1])):
            c = q[(q.stratum == s) & (q.y == y)]; H, F = (np.sort(c.image[c.hair == g].to_numpy().astype(str)) for g in (t, "free")); a, b = I19._max_subsample(H, F, p)
            for v, X, n in ((1, H, a), (0, F, b)): out += [(i, y, v, s) for i in np.random.default_rng(stable_int(DESIGN_SEED, tag, k, env, s, y, t, v)).choice(X, n, replace=False)] if n else []
    return pd.DataFrame(out, columns=["image", "y", "a", "stratum"])


def largest_remainder(x, total, lo, hi):
    """Integers near x with the given total, lo <= n <= hi; first the floor, then +1 by decreasing remainder (order of x breaks ties)."""
    x, lo, hi = np.asarray(x, float), np.asarray(lo, int), np.asarray(hi, int); n = np.clip(np.floor(x + 1e-9).astype(int), lo, hi)
    while n.sum() != total:
        s = 1 if n.sum() < total else -1; ok = (n < hi) if s > 0 else (n > lo)
        if not ok.any(): raise ValueError("no allocation")
        n[np.where(ok, s * (x - n), -np.inf).argmax()] += s
    return n


def cut(e, y, target, p, key):
    """Cut the rows of label y to `target` images: strata keep their shares, and inside every stratum the hair rate stays p up to one image."""
    g = e[e.y == y]; rest = e[e.y != y]; S = sorted(g.stratum.unique()); n = np.array([(g.stratum == s).sum() for s in S]); h = np.array([g.a[g.stratum == s].sum() for s in S])
    if target >= n.sum(): return e
    m = largest_remainder(n * target / n.sum(), target, 0 * n, n); lo, hi = np.maximum(0, m - (n - h)), np.minimum(h, m); u = largest_remainder(p * m, int(np.clip(round(p * target), lo.sum(), hi.sum())), lo, hi); keep = []
    for s, a, b in zip(S, u, m - u):
        for v, k in ((1, a), (0, b)): X = np.sort(g.image[(g.stratum == s) & (g.a == v)].to_numpy().astype(str)); keep += list(np.random.default_rng(stable_int(DESIGN_SEED, "cut", key, s, y, v)).choice(X, k, replace=False)) if k else []
    return pd.concat([g[g.image.isin(set(keep))], rest]).sort_values(["y", "a", "image"], ascending=[False, False, True]).reset_index(drop=True)


def main_design(d, tag="main", cuts=AREA_CUTS):
    """{(fold, set): rows}; sets train_/val_/rev_/corr_ + position, and clean.  d: image, y, source, area, hair, fold."""
    d = d.reset_index(drop=True); d["stratum"] = strata(d, cuts); E = {}
    for k in range(5):
        r = lc.split_rows(d.fold.to_numpy(), k)
        for t in POSITIONS:
            for env, role in (("train", "train"), ("val", "val"), ("rev", "test"), ("corr", "test")): E[(k, f"{env}_{t}")] = draw(d, r[role], t, env, k, tag)
        for y, p in ((1, RATES["train"][0]), (0, RATES["train"][1])):                    # both training sets of a fold: same number of melanomas and of others
            m = min(int((E[(k, f"train_{t}")].y == y).sum()) for t in POSITIONS)
            for t in POSITIONS: E[(k, f"train_{t}")] = cut(E[(k, f"train_{t}")], y, m, p, f"{tag}|{k}|{t}")
        c = d.iloc[r["test"]]; c = c[c.hair == "free"]; E[(k, "clean")] = pd.DataFrame({"image": c.image.astype(str), "y": c.y, "a": 0, "stratum": c.stratum})
    return E


def support(E):
    """Registered support rule of the main design, one row per fold."""
    out = []
    for k in range(5):
        r = {"fold": k, **{f"train_{t}_melanoma_with_hair": int(((E[(k, f"train_{t}")].y == 1) & (E[(k, f"train_{t}")].a == 1)).sum()) for t in POSITIONS}, **{f"rev_{t}_{n}": int((E[(k, f"rev_{t}")].y == y).sum()) for t in POSITIONS for y, n in ((1, "melanoma"), (0, "other"))}}
        r["ok"] = all(r[f"train_{t}_melanoma_with_hair"] >= MIN_HAIR_MEL and r[f"rev_{t}_melanoma"] >= MIN_REV_MEL and r[f"rev_{t}_other"] >= MIN_REV_BEN for t in POSITIONS); out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ second design: build_trap_envs, unchanged
def source_design(d):
    """build_trap_envs on the folds of this study.  The validation set of fold k is drawn by the same function and rule: its correlated set (90 / 10) of the fold that is validation here (k + 1)."""
    q = pd.DataFrame({"image_id": d.image.astype(str), "y": d.y.astype(int), "source": d.source, "fold": d.fold.astype(int), "group_A": d.hair.map({"free": "free", "inside": "trapA", "outside": "trapB"})}).reset_index(drop=True); O = I19.build_trap_envs(q); E = {}; c = lambda e: e.rename(columns={"image_id": "image", "source": "stratum"}).assign(image=lambda z: z.image.astype(str)).reset_index(drop=True)
    for k in range(5):
        for t, T in (("inside", "trapA"), ("outside", "trapB")): E[(k, f"train_{t}")] = c(O[(T, k, "train_corr")]); E[(k, f"val_{t}")] = c(O[(T, (k + 1) % 5, "test_corr")]); E[(k, f"rev_{t}")] = c(O[(T, k, "test_rev")]); E[(k, f"corr_{t}")] = c(O[(T, k, "test_corr")])
        E[(k, "clean")] = c(O[("trapA", k, "clean_test")])
    return E


def check_design(E, d):
    """Roles by fold, hair groups by set, no lesion group in two roles, identical clean set for both positions."""
    f, h, g, y = (dict(zip(d.image, d[c])) for c in ("fold", "hair", "group", "y"))
    for (k, s), e in E.items():
        want = {k} if s.split("_")[0] in ("rev", "corr", "clean") else {(k + 1) % 5} if s.startswith("val") else set(range(5)) - {k, (k + 1) % 5}; t = s.split("_")[-1]
        if not (e.image.is_unique and {f[i] for i in e.image} <= want and all(h[i] == (t if a else "free") for i, a in zip(e.image, e.a)) and all(y[i] == q for i, q in zip(e.image, e.y))): raise AssertionError(f"fold {k}, {s}: wrong fold, hair group or label")
    for k in range(5):
        G = {r: {g[i] for (j, s), e in E.items() if j == k and s.split("_")[0] in n for i in e.image} for r, n in (("train", ("train",)), ("val", ("val",)), ("test", ("rev", "corr", "clean")))}
        if G["train"] & G["val"] or G["train"] & G["test"] or G["val"] & G["test"]: raise AssertionError(f"fold {k}: a lesion group is in two roles")


def smd(x1, x0): s = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2); return float((np.mean(x1) - np.mean(x0)) / s) if len(x1) > 1 and len(x0) > 1 and s > 0 else np.nan


def balance(E, d):
    """Standardised difference in lesion area, hair minus free, per label: all images of the groups (before) and the drawn sets (after, mean over folds)."""
    ar = dict(zip(d.image, d.area)); R = []
    for t in POSITIONS:
        for y in (1, 0):
            q = d[d.y == y]; r = {"hair": t, "label": "melanoma" if y else "other", "before": smd(q.area[q.hair == t], q.area[q.hair == "free"])}
            for env in ("train", "val", "rev", "corr"):
                v = []
                for k in range(5): e = E[(k, f"{env}_{t}")]; e = e[e.y == y]; x = e.image.map(ar); v.append(smd(x[e.a == 1], x[e.a == 0]))
                r[env] = float(np.nanmean(v))
            R.append(r)
    return pd.DataFrame(R)


# ------------------------------------------------------------------ training sets for the arms (a8_raw_splits format)
class Store(N.Store):
    """A77's store over several files; a version is a list of (keys, features)."""
    @classmethod
    def load(cls, versions, only=None):
        z = {}
        for v in versions:
            K, F = [], []
            for p in FEATS[v]:
                q = np.load(p, allow_pickle=False); k, f = q["keys"].astype(str), q["F"]; s = np.ones(len(k), bool) if only is None else np.isin(k, sorted(only)); K.append(k[s]); F.append(f[s])
            k = np.concatenate(K); assert len(set(k)) == len(k), v; z[v] = (k, np.concatenate(F))
        return cls(z)


A77PD = Path("/workspace/data/natural19/pd"); FEATS = {"clean": [A77PD / "n19_clean.npz", PRIV / "pd/hl_clean.npz"], "masked": [PRIV / "pd/hl_masked.npz"], **{v: [A77PD / f"n19_{v}.npz", PRIV / f"pd/hl_{v}.npz"] for v in POSITIONS}}


def raw(tr, va, store, name, view="clean", feasible=None):
    """One training and one validation set in the a8_raw_splits format.  The hair label (0 / 1) is handed over for training rows only; there are no test rows.  feasible: T4 only."""
    from wtss.synthetic import presence_vector
    if feasible is not None: tr, va = (e[e.image.isin(feasible)] for e in (tr, va))
    n, m = len(tr), len(va); ids = np.concatenate([tr.image, va.image]).astype(str); y = np.concatenate([tr.y, va.y]).astype(int); assert len(set(ids)) == len(ids); nat = np.zeros((n + m, 1), int); nat[:n, 0] = tr.a.to_numpy(); pres = np.asarray(presence_vector(ids.tolist(), y.tolist(), 0, "train_corr"), bool); e = np.zeros(0, int); z = [np.zeros((0, 1024))] * 4
    return dict(split=name, tr=np.arange(n), va=np.arange(n, n + m), te=e, y=y, ids=ids, groups=ids, nat=nat, clean=lambda q: store.w(view, ids[np.asarray(q, int)]) if len(q) else z, disc=lambda q, v: store.w(v, ids[np.asarray(q, int)]) if len(q) else z, pres_tr=pres[:n], pres_va=pres[n:], pres_te=e.astype(bool))


def fit_arm(m, arm, tr, va, store, name, feasible):
    """(choice, grid, (head, transform), raw) of one arm: N0 / N1 whole image, M0 / M1 masked image (same code, other view), T4 whole image with both disc copies."""
    if arm == "T4": R = raw(tr, va, store, name, feasible=feasible); S = m.St.a8_sets("n19", raw=[R])[0]; assert all(len(t[1]) == 0 for t in S["test"].values()); return (*N.select_t(m, S, "T4"), R)
    R = raw(tr, va, store, name, view="masked" if arm[0] == "M" else "clean"); return (*N.select_n(m, R, "N" + arm[1]), R)


def load_design(): e = pd.read_csv(PRIV / "design.csv", dtype={"image": str, "stratum": str}); return {(q, k, s): g.reset_index(drop=True) for (q, k, s), g in e.groupby(["design", "fold", "set"], sort=False)}
