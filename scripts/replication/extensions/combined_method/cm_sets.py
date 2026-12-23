"""A84: the training and validation rows of every set and split in the a8_raw_splits format, the artifact labels of the validation images, and the lesion crops.
No test row is returned here (te is empty); the test inputs are read by cm_run.py score only."""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
import cm; lc, N, H = cm.lc, cm.N, cm.H; D = Path("/workspace/data"); W = cm.PRIV; CBD = D / "p16_cbdebug"
SPLITS = {"ISIC2018": (1, 2, 3, 4, 5), "ISIC2019": (1, 2, 3, 4, 5), "BCN20000": (0, 1, 2, 3, 4), "PAD": (0,), "HAM10000": (0,), "HIBA": (0, 1, 2, 3, 4), "ISIC2019b09": (2, 3, 4, 5), "hair": tuple(f"{k}-{t}" for k in range(5) for t in lc.POS)}
RECORDED = {"ISIC2018": ("a8_p3", "cbd"), "BCN20000": ("a8", "bcn"), "PAD": ("a8", "pad"), "HAM10000": ("a8_p3", "ham")}


class Files:
    """Features by image and version from npz files with keys and F (float16), read as float64.  files {version: [paths]}."""
    def __init__(self, files, only=None):
        self.z, self.p = {}, {}
        for v, P in files.items():
            K, F = [], []
            for p in P: q = np.load(p, allow_pickle=True); k = q["keys"].astype(str); f = q["F"]; s = np.ones(len(k), bool) if only is None else np.isin(k, sorted(only)); K.append(k[s]); F.append(f[s])
            k = np.concatenate(K); assert len(set(k)) == len(k), v; self.z[v] = np.concatenate(F); self.p[v] = {i: j for j, i in enumerate(k)}
    def rows(self, v, ids): X = self.z[v][[self.p[v][str(i)] for i in ids]].astype(np.float64); assert np.isfinite(X).all(); return X
    def w(self, v, ids): X = self.rows(v, ids) if len(ids) else np.zeros((0, 4, 1024)); return [X[:, j] for j in range(4)]


def crops(s, only=None):
    """crop(version, ids) of one set."""
    s = {"ISIC2019b09": "ISIC2019"}.get(s, s)
    if s != "BCN20000": f = Files({v: [W / f"crop/{s}_{v}.npz"] for v in cm.VIEWS}, only); return f.rows
    Z = {}
    for v in cm.VIEWS: q = "bcn" if v == "clean" else f"bcnloc_{v}"; k = np.load(D / f"final/pd/{q}.npz", allow_pickle=True)["keys"].astype(str); X = np.load(D / f"v7l_p1/zoom_{q}.npy", mmap_mode="r"); assert X.shape == (len(k), 2048); Z[v] = (X, {i: j for j, i in enumerate(k)})
    return lambda v, ids: np.asarray(Z[v][0][np.array([Z[v][1][str(i)] for i in ids], int)], np.float64)


def no_test(R): e = np.zeros(0, int); return {**R, "te": e, "pres_te": e.astype(bool)}


def cbd_labels(m, k, ids, part):
    import data as Dt; D16 = Dt.p16_data(); d = pd.read_csv(CBD / f"split{k}_{part}.csv"); d = d.assign(iid=[D16.image_id(x) for x in d["image"]]).set_index("iid").loc[list(ids)]; return (d[D16.ARTS].to_numpy() > .5).astype(int)


def n19_files(both): X = [N.PRIV, W / "n19x"] if both else [N.PRIV]; return {"clean": [N.PRIV / "pd/n19_clean.npz"], **{v: [p / f"pd/n19_{v}.npz" for p in X] for v in lc.POS}}


def n19_feasible(both):
    """bias 1: A77's table.  bias 0.9: also the images that had no mask in A77."""
    T = pd.concat([pd.read_csv(p / "table.csv", dtype={"image": str}) for p in ([N.PRIV, W / "n19x"] if both else [N.PRIV])]); return set(T.image[T.feasible])


def table_split(m, s):
    d = pd.read_csv(W / s / "table.csv", dtype={"image": str, "group": str}); F = Files({v: [W / f"pd/{s}_{v}.npz"] for v in cm.VIEWS}); ids = d.image.to_numpy().astype(str); f = lambda r, v: F.w(v, ids[np.asarray(r, int)])
    return m.St.split_from_table(ids, d.mal.to_numpy().astype(int), d.group.to_numpy(), d.pres.to_numpy().astype(bool), d.split.to_numpy(), np.zeros((len(d), 0), int), lambda r: f(r, "clean"), f, f, s)


def full(m, s, k):
    """The raw split with its test rows (used by no_test below, and by the scoring after the freeze)."""
    if s == "ISIC2018": R = m.St.a8_raw_splits("cbd")[k - 1]; assert R["split"] == f"split{k}"; return R
    if s == "BCN20000": R = m.St.a8_raw_splits("bcn")[k]; assert R["split"] == f"rs{k}"; return R
    if s in ("PAD", "HAM10000"): return table_split(m, s)
    if s == "HIBA": return lc.raw_split(lc.load_feats("HIBA"), k, True)
    raise KeyError(s)


def raw(m, s, k, crop=False, clean_only=False):
    """(training and validation rows without test rows, artifact labels of the validation images)."""
    if s in ("ISIC2019", "ISIC2019b09"):
        b = "1" if s == "ISIC2019" else "0.9"; S = N.split_set(b, k); f = n19_files(b == "0.9"); f = {"clean": f["clean"]} if clean_only else f; R = N.raw_split(S, Files(f), n19_feasible(b == "0.9"), N.name(b, k)); d = pd.read_csv(N.TRAPS / f"val_bias_{b}_{k}.csv"); d.index = N.plain(d.image); va = (d.loc[R["ids"][R["va"]], N.ARTS].to_numpy() > N.THR).astype(int); assert not set(R["ids"]) & set(S["test"].image)
    elif s == "hair":
        k, t = str(k).split("-"); E = H.load_design(); tr, va = E[("main", int(k), f"train_{t}")], E[("main", int(k), f"val_{t}")]; T = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); feas = set(T.image[T.feasible]); ids = set(tr.image) | set(va.image); R = H.raw(tr, va, H.Store.load(("clean",) + lc.POS, ids), f"hair_{k}_{t}", feasible=feas); va = va.set_index("image").a.loc[R["ids"][R["va"]]].to_numpy().astype(int)[:, None]
    else:
        R = no_test(full(m, s, k)); v = np.asarray(R["ids"])[R["va"]]; va = cbd_labels(m, k, v, "val") if s == "ISIC2018" else np.asarray(R["nat"])[R["va"]] if s == "BCN20000" else np.zeros((len(v), 0), int)
    assert len(R["te"]) == 0 and len(va) == len(R["va"])
    if crop: R = cm.with_crop(R, crops(s, None if s in ("BCN20000",) else set(map(str, np.asarray(R["ids"])[np.r_[R["tr"], R["va"]]]))))
    return R, va


def recorded(s, k, arm):
    """The committed setting of T3 / T4 on a split ({lambda, C, val, ...}) or None."""
    if s in RECORDED:
        f, ds = RECORDED[s]; sp = {"ISIC2018": f"split{k}", "BCN20000": f"rs{k}", "PAD": "E5", "HAM10000": "T2"}[s]; c = next(q for q in json.load(open(cm.ROOT / f"results/extensions/a7_a8_pad/choices_{f}.json"))["choices"] if (q["dataset"], q["split"], q["arm"]) == (ds, sp, arm)); return {"lambda": c["lambda"], "C": c["C"], "val": c["val_mean_auroc"], "n_originals": c["n_originals"], "train_class": c["train_class"]}
    if s == "ISIC2019": c = json.load(open(N.RES / "choices.json"))["sets"][N.name("1", k)]["choices"][arm]; return {"lambda": c["lambda"], "C": c["C"], "val": c["val_auroc"]}
    if s == "HIBA" and arm == "T4": c = json.load(open(cm.el.A74C))["datasets"]["HIBA"]["folds"][k]; assert c["fold"] == k; c = c["choices"]["T4"]; return {"lambda": c["lambda"], "C": c["C"], "val": c["val_mean_auroc"]}
    return None
