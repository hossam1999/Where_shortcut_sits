"""A77 (docs/extensions/natural19_20261222/PROTOCOL.md): shared code.  Reuses A74's lc.py (image path, placement, versions, hashes) and stages.fit8 / select8."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "loc_confirm")); import lc
assert Path(lc.__file__).resolve() == HERE.parent / "loc_confirm/lc.py"
ROOT = lc.ROOT; DOC = ROOT / "docs/extensions/natural19_20261222"; RES = ROOT / "results/extensions/natural19_20261222"; BRANCH = lc.BRANCH
PRIV = Path(os.environ.get("N19_PRIV", "/workspace/data/natural19")); TRAPS = PRIV / "traps/trap_sets"; TRAPS_COMMIT = "54b20fbcd53524616f64bb5b9237eebc2cb270b8"; EPVT = ROOT / "results/replication/epvt"
ARTS = ["dark_corner", "hair", "gel_border", "gel_bubble", "ruler", "ink", "patches", "vasc"]; THR = 0.6; SETS = [("1", k) for k in range(1, 6)] + [("0.9", 1)]; ARMS = ("N0", "N1", "T1", "T2", "T3", "T4")
EXPECT = {("1", 1): {"train": 12359, "val": 2059, "test": 6181, "test_mel": 1123}, ("0.9", 1): {"test": 6154, "test_mel": 1120}}
SEED, N_BOOT, MIN_VALID, PUBLISHED, READ_ERR = 20261224, 10_000, 9_900, 0.746, 0.005
name = lambda b, k: f"bias{b}_split{k}"
plain = lambda s: pd.Series(s, dtype=str).str.replace(r"\.\w+$", "", regex=True).str.replace("_downsampled", "", regex=False)


# ------------------------------------------------------------------ data
def split_table(part, b, k):
    """image, label of one released file; artifact labels (> 0.6) are returned for the training part only."""
    d = pd.read_csv(TRAPS / f"{part}_bias_{b}_{k}.csv"); out = pd.DataFrame({"image": plain(d.image).to_numpy(), "label": d.label.astype(int).to_numpy()}); assert out.image.is_unique
    if part == "train": out[ARTS] = (d[ARTS].to_numpy() > THR).astype(int)
    return out


def test_groups(b, k):
    """Artifact labels of a test file, for grouping in the report only (never called by the selection)."""
    d = pd.read_csv(TRAPS / f"test_bias_{b}_{k}.csv"); return pd.DataFrame((d[ARTS].to_numpy() > THR), columns=ARTS, index=plain(d.image).to_numpy())


def split_set(b, k):
    D = {p: split_table(p, b, k) for p in ("train", "val", "test")}; s = {p: set(d.image) for p, d in D.items()}
    if s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"]: raise AssertionError(f"{name(b, k)}: an image is in two parts")
    e = EXPECT.get((b, k), {})
    for p in D: assert len(D[p]) == e.get(p, len(D[p])), (name(b, k), p, len(D[p]))
    assert int(D["test"].label.sum()) == e.get("test_mel", int(D["test"].label.sum())); return D


def epvt_scores():
    s = pd.read_csv(EPVT / "arms/scores_test_bias1_0.9.csv.gz"); s = s[s.method == "EPVT"].copy(); s["image"] = plain(s.image).to_numpy(); return s


def check_epvt(b, test, s):
    s = s[s.bias == float(b)]; assert sorted(s.seed.unique()) == list(range(5)); want = dict(zip(test.image, test.label))
    for _, g in s.groupby("seed"): assert len(g) == len(want) and dict(zip(g.image, g.label.astype(int))) == want, "test IDs or labels differ from the EPVT scores"


def lesions():
    m = pd.read_csv(PRIV / "dl/ISIC_2019_Training_Metadata.csv", dtype=str); return dict(zip(plain(m.image), m.lesion_id))


def groups_of(images, les): return np.array([i if pd.isna(les.get(i, np.nan)) else f"lesion:{les[i]}" for i in images], dtype=object)      # an image without a lesion ID is its own group


# ------------------------------------------------------------------ features -> the a8_raw_splits format
class Store:
    """Private W features (n, 4, 1024), float16, by image and version."""
    def __init__(self, z): self.F = z; self.pos = {v: {i: j for j, i in enumerate(k)} for v, (k, _) in z.items()}
    def w(self, v, ids): X = self.F[v][1][[self.pos[v][i] for i in ids]].astype(np.float64); assert np.isfinite(X).all(); return [X[:, j] for j in range(4)]
    @classmethod
    def load(cls, versions=("clean",) + lc.POS):
        z = {}
        for v in versions: q = np.load(PRIV / f"pd/n19_{v}.npz", allow_pickle=False); z[v] = (q["keys"].astype(str), q["F"])
        return cls(z)


def raw_split(D, store, feasible, nm):
    """Training and validation originals that are feasible, in file order, for EVERY arm.  No test row is handed over; natural flags exist for training rows only."""
    from wtss.synthetic import presence_vector
    tr, va = (D[p][D[p].image.isin(feasible)].reset_index(drop=True) for p in ("train", "val")); n, m = len(tr), len(va); ids = np.concatenate([tr.image, va.image]).astype(str); y = np.concatenate([tr.label, va.label]).astype(int)
    nat = np.zeros((n + m, len(ARTS)), int); nat[:n] = tr[ARTS].to_numpy(); pres = np.asarray(presence_vector(ids.tolist(), y.tolist(), 0, "train_corr"), bool); e = np.zeros(0, int)
    return dict(split=nm, tr=np.arange(n), va=np.arange(n, n + m), te=e, y=y, ids=ids, groups=ids, nat=nat, clean=lambda q: store.w("clean", ids[np.asarray(q, int)]) if len(q) else [np.zeros((0, 1024))] * 4,
                disc=lambda q, v: store.w(v, ids[np.asarray(q, int)]) if len(q) else [np.zeros((0, 1024))] * 4, pres_tr=pres[:n], pres_va=pres[n:], pres_te=e.astype(bool))


# ------------------------------------------------------------------ arms
def fit_n(m, R, arm, cache):
    """N0 / N1: PairHead on the clean training rows only; N1 first erases the eligible artifact labels.  Returns fit(C) -> (head, transform, clean validation AUROC)."""
    from sklearn.metrics import roc_auc_score
    tr, va, y = R["tr"], R["va"], R["y"]; B, V = R["clean"](tr), R["clean"](va); used = m.VF.eligible(R["nat"][tr], y[tr]) if arm == "N1" else []; f = None
    if used:
        cut = np.cumsum([0] + [b.shape[1] for b in B]); fm = m.X.leace_dxd(np.concatenate(B, 1), y[tr], R["nat"][tr][:, used]); f = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(4)])(fm(np.concatenate(B, 1))); B, V = f(B), f(V)
    prep = m.St._feat(B)
    def fit(C): h = m.X.PairHead(C).fit(B, y[tr], np.arange(len(tr)), np.zeros(len(tr), int), prep=prep); h.used = used; return h, f or (lambda q: q), float(roc_auc_score(y[va], h.predict_proba(V)[:, 1]))
    return fit


def select_n(m, R, arm):
    fit = fit_n(m, R, arm, None); sc, fails, diag, keep = {}, {}, {}, {}
    for C in m.St.CS:
        h, tf, v = fit(C); mf = m.X.material_failure(h); sc[(0.0, C)] = v; keep[(0.0, C)] = (h, tf); diag[f"0.0|{C}"] = {"val": {"clean": v}, **m.X.fit_message(h), "material_failure": mf}
        if mf: fails[(0.0, C)] = mf
    k, status, guard = m.X.guarded_select(sc, fails); ch = {"n_tried": len(sc), "n_failed_candidates": len(fails), "guard_fired": guard, "failed": [{"C": c, "reason": r} for (_, c), r in fails.items()], "status": status}
    if k is None: return {"C": None, "lambda": None, **ch}, diag, None
    return {"C": k[1], "lambda": 0.0, "val_auroc": sc[k], **ch, "status": "ok"}, diag, keep[k]


def select_t(m, S, arm):
    """stages.select8 unchanged; the wrapper only keeps the fitted heads so that the chosen one need not be fitted twice."""
    keep = {}
    def fit(a, s, C, lam): r = m.St.fit8(a, s, C, lam); keep[(lam, C)] = r[:2]; return r
    ch, diag = m.St.select8(S, arm, fit=fit)
    if ch["C"] is None: return ch, diag, None
    ch["val_auroc"] = ch.pop("val_mean_auroc"); return ch, diag, keep[(ch["lambda"], ch["C"])]


def _leace_parts(tf, d=4096):
    """mu, L, R of the erasure map x -> x - ((x - mu) L) R inside a transform's closure, or None for the identity."""
    def walk(f, seen):
        if not callable(f) or not getattr(f, "__closure__", None) or id(f) in seen: return None
        seen.add(id(f)); c = dict(zip(f.__code__.co_freevars, (q.cell_contents for q in f.__closure__)))
        if {"mu", "L", "Rm"} <= set(c): return c["mu"], c["L"], c["Rm"]
        for v in c.values():
            r = walk(v, seen)
            if r is not None: return r
    return walk(tf, set())


def pack(h, tf):
    """The fitted classifier as plain arrays (for hashing and the one scoring)."""
    out = {"W": h.W, "mu_std": np.stack([s[0] for s in h.stats]), "sd_std": np.stack([s[1] for s in h.stats]), "used": np.array(list(map(int, h.used)), int)}
    e = _leace_parts(tf); assert (e is not None) == bool(len(out["used"]))
    if e is not None: out.update(e_mu=e[0], e_L=e[1], e_R=e[2])
    return out


def predict(m, P, B):
    """P(melanoma) of a packed classifier: erasure, then PairHead's own features and predict_proba."""
    B = [np.asarray(b, np.float64) for b in B]
    if "e_L" in P: Z = np.concatenate(B, 1); Z = Z - ((Z - P["e_mu"]) @ P["e_L"]) @ P["e_R"]; cut = np.cumsum([0] + [b.shape[1] for b in B]); B = [Z[:, cut[i]:cut[i + 1]] for i in range(4)]
    h = m.X.PairHead(1.0); h.stats = list(zip(P["mu_std"], P["sd_std"])); h.W = P["W"]; return h.predict_proba(B)[:, 1]
