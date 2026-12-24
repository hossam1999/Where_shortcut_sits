"""A87 (docs/extensions/retune_isic_20261224/PROTOCOL.md): shared code.  Settings chosen by five-fold cross-validation inside the training images only.
Reused unchanged: A84's fit_arm / fit_grid / erasure / rake_labels / balanced (cm), A83's solve and rw_all (fc), core.PairHead, A77's split tables, A84's feature files.  New here: the training-only loader, the folds, the loop over
the folds, the refit on all training images, the analysis.  Setting = (lambda, C); the classifiers of single images (N0, N1, RW-all) have lambda 0."""
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "combined_method")); import cm, cm_sets as Q
assert Path(cm.__file__).resolve() == EXT / "combined_method/cm.py"
lc, N, L, fo, ROOT, BRANCH, VIEWS = cm.lc, cm.N, cm.fc, cm.fo, cm.ROOT, cm.BRANCH, cm.VIEWS
DOC = ROOT / "docs/extensions/retune_isic_20261224"; RES = ROOT / "results/extensions/retune_isic_20261224"; PRED = ROOT / "results/predictions/A87_retune_isic"; PRIV = Path(os.environ.get("RT_PRIV", "/workspace/data/retune_isic"))
SEED, FOLDS, N_BOOT, MIN_VALID, LEVEL = 20261224, 5, 10_000, 9_900, 100 * (1 - .05 / 3); CS = cm.CS; SINGLE = tuple((0.0, c) for c in CS); SPLITS = (1, 2, 3, 4, 5)
ARMS = {"2018": ("N0", "N1", "RW-all", "T4", "T5"), "2019": ("N0", "N1", "RW-all")}; TRIPLE = {"T4": "T4", "T5": "V3"}; EVERY = ("N1", "RW-all"); BENCH = {"2018": "ISIC 2018", "2019": "ISIC 2019"}
RAW = {"2018": Path("/root/data/isic2018/ISIC2018_Task1-2_Training_Input"), "2019": N.PRIV / "images"}
grid = lambda arm: cm.GRID if arm in TRIPLE else SINGLE


# ------------------------------------------------------------------ the selection never opens a validation or test file
FORBIDDEN = re.compile(r"split\d+_(val|test)\.csv|(^|/)(val|test)_bias_|presence\.pkl|/results/predictions/|(^|/)scores?(/|_)|predictions")
_guard = {"on": False, "hook": False}


def guard(on=True):
    """While it is on, opening a file with validation or test rows, or with predictions, raises."""
    def hook(event, args):
        if _guard["on"] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) and FORBIDDEN.search(os.fsdecode(args[0])): raise PermissionError(f"the selection may not open {os.fsdecode(args[0])}")
    if not _guard["hook"]: sys.addaudithook(hook); _guard["hook"] = True
    _guard["on"] = on


# ------------------------------------------------------------------ training rows
def lesion_groups(ids, les, sha):
    """Group of every image: images with the same lesion ID or the same file bytes are joined (also through each other); others are alone."""
    p = list(range(len(ids))); seen = {}
    def root(i):
        while p[i] != i: p[i] = p[p[i]]; i = p[i]
        return i
    for i, q in enumerate(ids):
        for key in ([] if pd.isna(les.get(q, np.nan)) else [("lesion", les[q])]) + ([("file", sha[q])] if q in sha else []):
            if key in seen: a, b = root(i), root(seen[key]); p[max(a, b)] = min(a, b)
            else: seen[key] = i
    return np.array([root(i) for i in range(len(ids))])


def train_table(bench, k):
    """image, label and natural artifact labels of the released TRAINING file, restricted to the images with disc copies (the rows of every classifier in A75, A77, A83, A84), in file order."""
    if bench == "2019": d = N.split_table("train", "1", k); return d[d.image.isin(Q.n19_feasible(False))].reset_index(drop=True), list(N.ARTS)
    import data as Dt; D16 = Dt.p16_data(); d = pd.read_csv(Q.CBD / f"split{k}_train.csv"); f = set(np.load(Q.CBD / "location/disc_images.npz")["ids"].astype(str)); t = pd.DataFrame({"image": [D16.image_id(x) for x in d.image], "label": d.label.astype(int)}); t[D16.ARTS] = (d[D16.ARTS].to_numpy() > .5).astype(int)
    return t[t.image.isin(f)].reset_index(drop=True), list(D16.ARTS)


def files(bench, copies): v = VIEWS if copies else ("clean",); return {q: [Q.D / f"final/pd/{'cbd224' if q == 'clean' else 'cbdloc_' + q}.npz"] if bench == "2018" else [N.PRIV / f"pd/n19_{q}.npz"] for q in v}


def file_hashes(): d = pd.read_csv(PRIV / "file_sha256.csv", dtype=str); return {b: dict(zip(g.image, g.sha256)) for b, g in d.groupby("bench")}


def load(bench, k, copies=False, crop=False):
    """The training rows of one split in the a8_raw_splits format; validation and test parts are empty."""
    t, arts = train_table(bench, k); ids = t.image.to_numpy().astype(str); assert len(set(ids)) == len(ids); F = Q.Files(files(bench, copies), set(ids)); n = len(t); e = np.zeros(0, int)
    R = dict(split=f"{bench} split {k}", ids=ids, y=t.label.to_numpy().astype(int), nat=t[arts].to_numpy().astype(int), tr=np.arange(n), va=e, te=e, clean=lambda q: F.w("clean", ids[np.asarray(q, int)]), disc=lambda q, v: F.w(v, ids[np.asarray(q, int)]), pres_tr=np.zeros(n, bool), pres_va=e.astype(bool), pres_te=e.astype(bool))
    R["groups"] = lesion_groups(ids, N.lesions() if bench == "2019" else {}, file_hashes()[bench]); return cm.with_crop(R, Q.crops("ISIC" + bench, set(ids))) if crop else R


def folds(y, groups, seed=SEED):
    """[(fitted rows, held-out rows)] x 5: stratified by label, a group is never divided."""
    from sklearn.model_selection import StratifiedGroupKFold
    K = [(np.sort(a), np.sort(b)) for a, b in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)]
    for a, b in K:
        if set(a) & set(b) or set(groups[a]) & set(groups[b]) or len(a) + len(b) != len(y): raise AssertionError("a fold mixes fitted and held-out rows")
    assert (np.sort(np.concatenate([b for _, b in K])) == np.arange(len(y))).all(); return K


def part(R, a, b):
    """The rows a as training part and b as held-out part.  Every held-out image has its unmarked, inside and outside copy (pres_va all true)."""
    return {**R, "tr": np.asarray(a), "va": np.asarray(b), "te": np.zeros(0, int), "pres_va": np.ones(len(b), bool)}


# ------------------------------------------------------------------ classifiers
def weights_of(m, arm, A, y): return L.rw_all(m, A, y) if arm == "RW-all" else (np.ones(len(y)), None)


def fit_single(m, R, arm, settings=SINGLE):
    """N0, N1, RW-all on R's training part for every C; weighted AUROC on R's held-out part.  Returns (scores, failures, report)."""
    a, b, y = R["tr"], R["va"], R["y"]; B = R["clean"](a); A = R["nat"][a]; u, wi = weights_of(m, arm, A, y[a]); e, used = cm.erasure(m, B, y[a], A) if arm == "N1" else (None, []); B = cm.apply(e, B); h = m.X.PairHead(1.0).fit_stats(B); x = h.features(B); del B
    F = cm.fit_grid(m, x, y[a], np.arange(len(a)), np.zeros((0, 3), int), u, list(settings)); V = h.features(cm.apply(e, R["clean"](b))); w, vi = cm.rake_labels(m, R["nat"][b], y[b]); sc, fails, rep = {}, {}, {}
    for s, r in F.items():
        z = V @ r["W"][:-1] + r["W"][-1]; sc[s] = cm.auc(y[b], z[:, 1] - z[:, 0], w); mf = m.X.material_failure(cm.head(m, h.stats, r)); rep[f"{s[0]}|{s[1]}"] = {"score": sc[s], "plain": cm.auc(y[b], z[:, 1] - z[:, 0]), "n_iter": r["n_iter"], "material_failure": mf}
        if mf: fails[s] = mf
    return sc, fails, {"grid": rep, "erased": used, "training_weights": wi, "held_out_weights": vi}


def fit_triple(m, R, arm):
    """T4, T5: A84's own fit_arm; its balanced score is the weighted AUROC averaged over the unmarked, inside and outside copies."""
    res, rep, _ = cm.fit_arm(m, R, TRIPLE[arm], R["nat"][R["va"]]); return res["balanced"], res["fails"], {"grid": {s: {"score": q["balanced"], "by_copy": q["balanced_by_version"], "plain": float(np.mean(list(q["plain_by_version"].values()))), "n_iter": q["n_iter"], "material_failure": q["material_failure"]} for s, q in rep.items()}, "erased": res["info"]["erased"], "training_weights": res["info"]["training_weights"], "held_out_weights": res["info"]["validation_weights"]}


def cross_validate(m, R, arm, seed=SEED, tick=lambda *a: None):
    """{setting: mean held-out score}, {setting: reason of a failure in any fold}, reports of the folds."""
    y = R["y"]; K = folds(y, R["groups"], seed); S, bad, rep = [], {}, []
    for i, (a, b) in enumerate(K):
        sc, f, r = (fit_triple if arm in TRIPLE else fit_single)(m, part(R, a, b), arm); assert set(sc) == set(grid(arm)); S.append(sc); [bad.setdefault(s, f"fold {i}: {q}") for s, q in f.items()]; rep.append({"fold": i, "fitted": len(a), "held_out": len(b), "held_out_melanoma": int(y[b].sum()), "held_out_sha256": lc.sha_text(R["ids"][b]), **r}); tick(i)
    return {s: float(np.mean([q[s] for q in S])) for s in grid(arm)}, bad, rep


def choose(m, scores, failures):
    """Highest mean score; ties to the smaller lambda, then the smaller C; a failed setting is excluded.  None if no setting is usable."""
    return m.X.select_valid(scores, list(failures))


def refit(m, R, arm, settings):
    """Fits on all training images.  Single images: A83's solver (equal weights = PairHead.fit).  T4, T5: A84's fit.  Returns {setting: (packed classifier, reason of a failure or None, iterations)}."""
    tr, y = np.arange(len(R["y"])), R["y"]; o = {}
    if arm in TRIPLE:
        w, erase, crop = cm.ARMS[TRIPLE[arm]]; B, yt, orig, trip, A = cm.triplets({**R, "tr": tr}); assert len(B) == (6 if crop else 4); u = cm.rake_labels(m, R["nat"], y)[0] if w else np.ones(len(y)); e, used = cm.erasure(m, B, yt, A) if erase else (None, []); B = cm.apply(e, B); h = m.X.PairHead(1.0).fit_stats(B); x = h.features(B); del B
        for s, r in cm.fit_grid(m, x, yt, orig, trip, u, list(settings)).items(): o[s] = (cm.pack(h.stats, r["W"], e, used), m.X.material_failure(cm.head(m, h.stats, r)), r["n_iter"])
        return o
    B = R["clean"](tr); u, _ = weights_of(m, arm, R["nat"], y); e, used = cm.erasure(m, B, y, R["nat"]) if arm == "N1" else (None, []); B = cm.apply(e, B); stats, x = m.St._feat(B); del B
    for s in settings: h = m.X.PairHead(s[1]); h.stats = stats; L.solve(m, h, x, y, u); o[s] = (cm.pack(stats, h.W, e, used), m.X.material_failure(h), h.n_iter)
    return o


# ------------------------------------------------------------------ analysis
def row(bench, kind, q, est, d=None, primary=False, **kw):
    r = {"label": "*", "benchmark": BENCH.get(bench, bench), "kind": kind, "quantity": q, "estimate": float(est)}
    if d is not None:
        r["lo95"], r["hi95"], r["n_valid"] = lc.interval(d, 95)
        if primary: r["lo9833"], r["hi9833"], _ = lc.interval(d, LEVEL); r["result"] = "no verdict (too few valid draws)" if r["n_valid"] < MIN_VALID else "above 0" if r["lo9833"] > 0 else "below 0" if r["hi9833"] < 0 else "includes 0"
    return {**r, **kw}


def draws_2018(G, n=N_BOOT, seed=SEED):
    """A75's estimator: one multinomial weight per unique image, shared by splits and classifiers; mean over seeds.  G {(classifier, split, seed): frame}."""
    import cp_score as A75; from wtss.stats import _WeightedAUC; ks = sorted({k for _, k, _ in G}); ref = {k: next(g for (a, q, _), g in G.items() if q == k and a == "N0 | new").reset_index(drop=True) for k in ks}; f = {}
    for (a, k, s), g in G.items(): q = g.set_index("image").loc[ref[k].image]; assert len(q) == len(g) == len(ref[k]) and (q.label.to_numpy() == ref[k].label.to_numpy()).all(); f[(a, k, s)] = _WeightedAUC(ref[k].label.to_numpy().astype(int), q.score.to_numpy(float))
    ids = np.concatenate([ref[k].image for k in ks]); off = np.cumsum([0] + [len(ref[k]) for k in ks]); D = {q: [] for q in f}
    for w in A75.bench().weights(ids, n, seed):
        for q, fn in f.items(): i = ks.index(q[1]); D[q].append(fn(w[:, off[i]:off[i + 1]]))
    D = {q: np.concatenate(v) for q, v in D.items()}; o = {(a, k): np.mean([D[q] for q in D if q[:2] == (a, k)], 0) for a, k in {q[:2] for q in D}}; return {q: float(v[0]) for q, v in o.items()}, {q: v[1:] for q, v in o.items()}


def draws_2019(G, n=N_BOOT, seed=SEED):
    """A77's estimator: one Poisson weight per lesion group, shared by splits and classifiers."""
    import n19_run as A77; u = {}
    for g in G.values(): u.update(zip(g.image, "g" + g.group.astype(int).astype(str).str.zfill(7)))
    pt, D, _ = A77.Boot(u, n, seed).run({(a, k): (tuple(g.image), g.label.to_numpy(), g.score.to_numpy(float)) for (a, k, _), g in G.items()}); return pt, D


def rows(bench, pt, D):
    """All rows of one benchmark.  Classifier names: 'N1 | new', 'N1 | old', 'N1 | C=3', 'CPT | old'."""
    names = {a for a, _ in pt}; M = lambda S, a: np.mean([S[(a, k)] for k in SPLITS], 0); c = lambda q, a, b, p=False: row(bench, "primary" if p else "contrast", q, M(pt, a) - M(pt, b), M(D, a) - M(D, b), p); new = [f"{a} | new" for a in ARMS[bench]]; out = [c(("P1" if bench == "2018" else "P2") + ": RW-all - N1", "RW-all | new", "N1 | new", True)]
    if bench == "2018": out += [c("P3: T5 - RW-all", "T5 | new", "RW-all | new", True), c("T4 - CPT", "T4 | new", "CPT | old"), c("T5 - CPT", "T5 | new", "CPT | old")]
    out += [row(bench, "auroc", a, M(pt, a), M(D, a)) for a in new + sorted(names - set(new) - {q for q in names if "| C=" in q})] + [row(bench, "every C", f"{a} | C={C:g}", M(pt, f"{a} | C={C:g}"), M(D, f"{a} | C={C:g}")) for a in EVERY for C in CS if all((f"{a} | C={C:g}", k) in pt for k in SPLITS)]
    return out + [row(bench, "per split", a, pt[(a, k)], D[(a, k)], split=k) for a in sorted(names) for k in SPLITS if (a, k) in pt] + [row(bench, "contrast per split", "RW-all - N1", pt[("RW-all | new", k)] - pt[("N1 | new", k)], D[("RW-all | new", k)] - D[("N1 | new", k)], split=k) for k in SPLITS]


def verdict(R):
    """The registered wording (section 4)."""
    P = {r["quantity"][:2]: r for r in R if r["kind"] == "primary"}; a, b, c = (P[q]["result"] for q in ("P1", "P2", "P3")); names = {"P1": "ISIC 2018", "P2": "ISIC 2019"}; ok = [names[q] for q in ("P1", "P2") if P[q]["result"] == "above 0"]; low = [names[q] for q in ("P1", "P2") if P[q]["result"] == "below 0"]
    t = "Reweighting did better than erasure in both benchmarks, also when settings were chosen on training images only" if len(ok) == 2 else "; ".join(f"Erasure did better in {q}" for q in low) + "; the general claim is withdrawn" if low else f"the claim that reweighting did better than erasure is kept only for {ok[0]}" if ok else "the claim that reweighting did better than erasure is kept for neither benchmark"
    q = next(r for r in R if r["quantity"] == "T4 - CPT"); return {"P1": a, "P2": b, "P3": c, "wording P1 and P2": t, "wording P3": "the lead of T5 over reweighting alone is kept" if c == "above 0" else "the lead of the reweighted method over reweighting alone in ISIC 2018 depended on the choice of settings",
        "wording T4 - CPT": "T4 is above CPT with these settings" if q["lo95"] > 0 else "T4 is below CPT with these settings" if q["hi95"] < 0 else "no lead over CPT was shown with these settings"}
