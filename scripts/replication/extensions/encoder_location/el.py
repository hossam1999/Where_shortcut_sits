"""A81 (docs/extensions/encoder_location_20261223/PROTOCOL.md, with Addendum 1: no MSKCC): shared code.  Only the encoder changes; A74's lc and A79's hl / hl_run are reused unchanged."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent
for p in ("final_outputs", "loc_confirm", "natural19", "cpt", "hair_location"):
    if str(EXT / p) not in sys.path: sys.path.insert(0, str(EXT / p))
import lc, hl as H, fo
assert Path(lc.__file__).resolve() == EXT / "loc_confirm/lc.py" and Path(H.__file__).resolve() == EXT / "hair_location/hl.py" and Path(fo.__file__).resolve() == EXT / "final_outputs/fo.py"
N, ROOT = H.N, lc.ROOT; DOC = ROOT / "docs/extensions/encoder_location_20261223"; RES = ROOT / "results/extensions/encoder_location_20261223"; PRED = ROOT / "results/predictions/A81_encoder_location"; BRANCH = lc.BRANCH
PRIV = Path(os.environ.get("EL_PRIV", "/workspace/data/encoder_location")); HIBA = lc.PRIV / "HIBA"
ENC = {"DINO": {"v8": "dino", "dim": 1024, "blocks": (15, 18, 21), "name": "DINOv2-L"}, "DL": {"v8": "dl", "dim": 768, "blocks": (8, 9, 11), "name": "DermLIP PanDerm-B"}}; PARTS = ("HIBA", "hair")
LEVEL = 98.75; MIN_VALID = 9_900; DISC = ("A1-in", "A1-out"); ARMS = ("M0", "N0"); PLACE = {"HIBA": "HIBA", "hair": "ISIC 2019 (natural hair)"}
A74C, A79C = (ROOT / f"results/extensions/{s}/choices.json" for s in ("loc_confirm_20261222", "hair_location_20261223"))


# ------------------------------------------------------------------ inventory: everything but the encoder is A74's and A79's, by hash
def inventory():
    """Compare every reused private file and every reused script with the hashes frozen by A74 and A79.  Returns {file: sha256}; raises on a difference."""
    a, b = json.load(open(A74C)), json.load(open(A79C)); out = {}
    want = {HIBA / "table.csv": a["datasets"]["HIBA"]["table_sha256"], HIBA / "masks224.npy": a["datasets"]["HIBA"]["sha256"]["masks224"], **{H.PRIV / f: b["inputs_sha256"][f] for f in ("design.csv", "cohort.csv", "place.csv", "masks224.npy")}}
    want.update({ROOT / c: h for j in (a, b) for c, h in j["code_sha256"].items()})
    for p, h in want.items():
        out[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)] = h
        if lc.sha_file(p) != h: raise AssertionError(f"{p} differs from the hash frozen by A74 / A79")
    return out


def hiba_table(): d = pd.read_csv(HIBA / "table.csv", dtype={"group": str, "image": str}); return d, d[d.feasible].reset_index(drop=True)


def main_design(): e = pd.read_csv(H.PRIV / "design.csv", dtype={"image": str, "stratum": str}); return e[e.design == "main"].reset_index(drop=True)


# ------------------------------------------------------------------ features of one encoder
def disc_file(enc, v): return PRIV / f"feats/HIBA_{v}_{ENC[enc]['v8']}_masked.npy"


def hair_file(enc, v): return PRIV / f"pd/hair_{v}_{enc}.npz"


def feature_hashes(enc): return {p.relative_to(PRIV).as_posix(): lc.sha_file(p) for p in [disc_file(enc, v) for v in ("clean",) + lc.POS] + [hair_file(enc, v) for v in ("clean", "masked")]}


def disc_feats(enc):
    """A74's Feats object with this encoder's masked view; no whole-image blocks (A1 reads the masked view only)."""
    _, d = hiba_table(); M = {}
    for v in ("clean",) + lc.POS:
        nm = pd.read_csv(PRIV / f"feats/HIBA_{v}_{ENC[enc]['v8']}_names.csv", dtype=str).name.to_numpy(); assert (nm == d.image.to_numpy()).all(); M[v] = np.load(disc_file(enc, v)); assert M[v].shape == (len(d), 2 * ENC[enc]["dim"])
    return lc.Feats({}, M, d)


def hair_store(enc, only=None):
    z = {}
    for v in ("clean", "masked"): q = np.load(hair_file(enc, v), allow_pickle=False); k = q["keys"].astype(str); s = np.ones(len(k), bool) if only is None else np.isin(k, sorted(only)); assert q["F"].shape[1:] == (4, ENC[enc]["dim"]) and len(set(k)) == len(k); z[v] = (k[s], q["F"][s])
    return H.Store(z)


# ------------------------------------------------------------------ committed prediction files (A80's columns and group numbers)
INV = {"clean": "unmodified", "outside": "disc outside", "inside": "disc inside"}; BASE = {"HIBA": "A74_loc_confirm/HIBA.csv.gz", "hair": "A79_hair_location/main_design.csv.gz"}


def base(part):
    """A74's / A79's committed rows of the classifiers this study refits; the score column is PanDerm-L's."""
    f = fo.PRED / BASE[part]; assert fo.sha(f) == json.load(open(fo.PRED / "manifest.json"))["files"][BASE[part]]["sha256"]; d = fo.check_table(pd.read_csv(f, dtype={"image": str}, float_precision="round_trip"))
    return (d[d.model.isin(DISC) & d.test_condition.isin(INV.values())] if part == "HIBA" else d[d.model.isin(ARMS)]).reset_index(drop=True)


def public(part, enc, P):
    """The committed rows with this encoder's scores.  P: fold, model, train_condition, image, score (+ test_condition for HIBA).  Images, labels, sets and groups stay A74's / A79's."""
    b = base(part); on = ["fold", "model", "train_condition", "image"] + (["test_condition"] if part == "HIBA" else []); m = b.drop(columns="score").merge(P[on + ["score"]], on=on, how="left", validate="one_to_one" if part == "HIBA" else "many_to_one")
    assert len(m) == len(b) and m.score.notna().all() and (m.image == b.image).all(); m["study"] = "A81"; m["model"] = ENC[enc]["name"] + ", " + m.model; return fo.check_table(m[list(b.columns)])


def pred_file(part, enc): return PRED / part / f"{enc}.csv.gz"


def load(part, enc):
    """Predictions for the analysis: PanDerm-L from A74 / A79 (enc = 'PD') or this study's committed file."""
    if enc == "PD": return base(part)
    p = pred_file(part, enc); assert fo.sha(p) == json.load(open(PRED / "manifest.json"))["files"][f"{part}/{enc}.csv.gz"]["sha256"]; d = fo.check_table(pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")); d["model"] = d.model.str.split(", ").str[-1]
    k = ["image", "fold", "model", "train_condition", "test_condition", "label", "group"]; b = base(part); assert (d[k].astype(str).to_numpy() == b[k].astype(str).to_numpy()).all(), "rows differ from A74 / A79"; return d


# ------------------------------------------------------------------ analysis
W = ("The location effect also appeared with {} in {}", "The location effect was not confirmed with {} in {}", "With {}, the interaction was reversed in {}")


def result(r, enc, part): return "no verdict (too few valid draws)" if r["n_valid"] < MIN_VALID else W[0 if r["lo9875"] > 0 else 2 if r["hi9875"] < 0 else 1].format(ENC[enc]["name"], PLACE[part])


def row(kind, q, est, d, primary=False, **kw):
    lo, hi, n = lc.interval(d, 95); r = {"label": "*", "kind": kind, "quantity": q, "estimate": float(est), "lo95": lo, "hi95": hi, "n_valid": n}
    if primary: r["lo9875"], r["hi9875"], _ = lc.interval(d, LEVEL)
    return {**r, **kw}


def disc_draws(boot, d, n=lc.N_BOOT):
    """lc.analyse (A74's estimator, seed and group draws) on one encoder's committed rows."""
    inv = {b: a for a, b in INV.items()}; d = d.assign(version=d.test_condition.map(inv), g="g" + d.group.astype(str).str.zfill(7)); ref, P = None, {}
    for (c, v), q in d.groupby(["model", "version"], sort=False):
        L = [q[q.fold == k] for k in range(lc.K_FOLDS)]; key = [x[["image", "g", "label"]].astype(str).to_numpy() for x in L]; ref = ref or (key, [(x.label.to_numpy().astype(int), x.g.to_numpy()) for x in L]); assert all((a == b).all() for a, b in zip(key, ref[0])); P[(c, v)] = [np.column_stack([1 - x.score, x.score]) for x in L]
    return lc.analyse(boot, P, ref[1], n)


def disc_rows(R, enc, ref=None):
    """Rows of one encoder; ref: PanDerm-L's result for the paired difference."""
    out = [row("primary", "I = loss(A1-in) - loss(A1-out)", R["contrast"]["I"], R["contrast_draws"]["I"], True)]; out += [row("loss", q, v, R["contrast_draws"][q]) for q, v in R["contrast"].items() if q != "I"]
    for (m, c, v), x in R["point"].items():
        if m in ("auroc", "bacc"): out.append(row({"auroc": "auroc", "bacc": "balanced accuracy at 0.5"}[m], f"{c}, {INV[v]}", x, R["draws"][(m, c, v)]))
    if ref is not None: out.append(row("encoder difference", "I(PanDerm-L) - I", ref["contrast"]["I"] - R["contrast"]["I"], ref["contrast_draws"]["I"] - R["contrast_draws"]["I"]))
    return out, [{"label": "*", "fold": k, "quantity": q, "value": float(v)} for k, x in enumerate(R["contrast_per_fold"]) for q, v in x.items()]


def hair_frames(d):
    s = d.test_condition.map(lambda t: "clean" if t.startswith("unmodified") else ("rev_" if t.startswith("reversed") else "corr_") + t.split()[-1]); d = d.assign(set=s, trained=d.train_condition.str[5:]); g = "g" + d.group.astype(str).str.zfill(7)
    return {(a, t, int(k), z): (tuple(q.image), q.label.to_numpy(), q.score.to_numpy()) for (a, t, k, z), q in d.groupby(["model", "trained", "fold", "set"], sort=False)}, dict(zip(d.image, g))


def hair_draws(d, n=H.N_BOOT):
    """A77.Boot with A79's seed (hl_run.analyse), then means over folds."""
    import n19_run as A77; C, u = hair_frames(d); pt, D, _ = A77.Boot(u, n, H.SEED).run(C); return pt, D


def hair_contrasts(X):
    """X(arm, trained, set) -> value(s)."""
    import hl_run as R; o = lambda t: X("M0", t, f"rev_{t}") - X("N0", t, f"rev_{t}")
    return {"I = interaction of M0": R.interaction(X, "M0"), "I of N0": R.interaction(X, "N0"), **{f"loss of {a}, trained with hair {t}": R.loss(X, a, t) for a in ARMS for t in H.POSITIONS}, **{f"M0 - N0, hair {t}": o(t) for t in H.POSITIONS}, "(M0 - N0) with hair outside minus (M0 - N0) with hair inside": o("outside") - o("inside")}


def hair_rows(R, enc, d, ref=None):
    pt, D = R; me = lambda z: (lambda a, t, s: np.mean([z[(a, t, k, s)] for k in range(5)], 0)); p, q = hair_contrasts(me(pt)), hair_contrasts(me(D)); out = [row("primary" if n.startswith("I =") else "loss" if n.startswith("loss") else "contrast", n, v, q[n], n.startswith("I =")) for n, v in p.items()]
    out += [row("auroc", f"{a}, trained {t}, {s}", me(pt)(a, t, s), me(D)(a, t, s)) for a in ARMS for t in H.POSITIONS for s in H.TEST_SETS] + hair_bacc(d)
    if ref is not None: k = "I = interaction of M0"; out.append(row("encoder difference", "I(PanDerm-L) - I", hair_contrasts(me(ref[0]))[k] - p[k], hair_contrasts(me(ref[1]))[k] - q[k]))
    return out, [{"label": "*", "fold": k, "quantity": n, "value": float(v)} for k in range(5) for n, v in hair_contrasts(lambda a, t, s: pt[(a, t, k, s)]).items()]


def hair_bacc(d):
    """Balanced accuracy at 0.5 per test set: A80's estimator (fo_binary.ratios and its Poisson group weights)."""
    import fo_binary as B; out = []
    for te, z in d.groupby("test_condition", sort=False):
        F = {k: g.drop_duplicates("image")[["image", "label", "group"]].reset_index(drop=True) for k, g in z.groupby("fold")}; T = {k: f.label.to_numpy().astype(bool) for k, f in F.items()}; hit = {c: {k: g[g.fold == k].set_index("image").score.loc[F[k].image].to_numpy() > .5 for k in F} for c, g in z.groupby(["model", "train_condition"], sort=False)}
        def f(Wt, h): return np.mean([B.ratios(Wt[k] @ (h[k] & T[k]), Wt[k] @ (~h[k] & T[k]), Wt[k] @ (~h[k] & ~T[k]), Wt[k] @ (h[k] & ~T[k]))["balanced_accuracy"] for k in F], 0)
        D = {c: [] for c in hit}
        for Wt in B.weights("A79", te, F):
            for c in hit: D[c].append(f({k: w.astype(float) for k, w in Wt.items()}, hit[c]))
        for (a, t), h in hit.items(): out.append(row("balanced accuracy at 0.5", f"{a}, trained {t[5:]}, {te}", f({k: np.ones((1, len(T[k]))) for k in F}, h)[0], np.concatenate(D[(a, t)])))
    return out


def informative(rows, part):
    """Registered rule: a masked classifier whose AUROC on clean images has a 95 % interval that reaches 0.5."""
    q = [f"{c}, unmodified" for c in DISC] if part == "HIBA" else [f"M0, trained {t}, clean" for t in H.POSITIONS]; r = [x for x in rows if x["kind"] == "auroc" and x["quantity"] in q]; assert len(r) == 2; return [x["quantity"] for x in r if x["lo95"] <= 0.5]


def analyse(part, frames):
    """frames {'PD': rows, enc: rows, ...} -> {enc: {'rows', 'per_fold', 'uninformative'}}."""
    out = {}
    if part == "HIBA": boot = lc.cpu_mods().boot; R = {e: disc_draws(boot, d) for e, d in frames.items()}; make = lambda e: disc_rows(R[e], e, None if e == "PD" else R["PD"])
    else: R = {e: hair_draws(d) for e, d in frames.items()}; make = lambda e: hair_rows(R[e], e, frames[e], None if e == "PD" else R["PD"])
    for e in frames:
        r, f = make(e); u = informative(r, part)
        if e != "PD": r[0]["result"] = result(r[0], e, part)
        out[e] = {"rows": r, "per_fold": f, "uninformative": u}
    return out


def reproduce():
    """Section 5: PanDerm-L's two published interactions from results/predictions/, to 1e-9 (estimate, 95 % and 97.5 % limits)."""
    a = pd.read_csv(ROOT / "results/extensions/loc_confirm_20261222/results.csv"); a = a[(a.dataset == "HIBA") & a.quantity.str.startswith("H1")].iloc[0]; b = pd.read_csv(ROOT / "results/extensions/hair_location_20261223/results.csv"); b = b[(b.kind == "primary") & b.quantity.str.startswith("H1")].iloc[0]; out = {}
    boot = lc.cpu_mods().boot; R = disc_draws(boot, base("HIBA")); pt, D = hair_draws(base("hair")); me = lambda z: (lambda x, t, s: np.mean([z[(x, t, k, s)] for k in range(5)], 0)); k = "I = interaction of M0"
    for n, est, d, w in (("HIBA", R["contrast"]["I"], R["contrast_draws"]["I"], a), ("hair", hair_contrasts(me(pt))[k], hair_contrasts(me(D))[k], b)):
        g = dict(zip(("lo95", "hi95"), lc.interval(d, 95)[:2])); g.update(zip(("lo975", "hi975"), lc.interval(d, 97.5)[:2])); g["estimate"] = float(est); out[n] = {q: {"recomputed": float(v), "published": float(w[q]), "difference": float(v) - float(w[q])} for q, v in g.items()}
        if max(abs(x["difference"]) for x in out[n].values()) > 1e-9: raise AssertionError(f"{n}: PanDerm-L's interaction is not reproduced: {out[n]}")
    return out
