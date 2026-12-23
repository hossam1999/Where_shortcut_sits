"""A83 (docs/extensions/final_checks_20261223/PROTOCOL.md): shared code of the four checks.  A74's lc, A77's n19, A79's hl and A81's el are reused unchanged; new here are the weights, the weighted fits and the analysis."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "encoder_location")); import el
assert Path(el.__file__).resolve() == EXT / "encoder_location/el.py"
lc, H, N, fo = el.lc, el.H, el.N, el.fo; ROOT = lc.ROOT; DOC = ROOT / "docs/extensions/final_checks_20261223"; RES = ROOT / "results/extensions/final_checks_20261223"; PRED = ROOT / "results/predictions/A83_final_checks"; BRANCH = lc.BRANCH
PRIV = Path(os.environ.get("FC_PRIV", "/workspace/data/final_checks")); LEVEL = 100 * (1 - .05 / 6); MIN_VALID = 9_900; SEED = 20261223; CS = (0.3, 1.0, 3.0, 10.0, 30.0); ROUNDS, TOL = 200, 1e-6
LINKS = (50, 60, 70, 80, 90); SEEDS = (0, 1, 2, 3, 4); BASELINES = ("RW-all", "RW-hair", "SUB-hair", "DRO-hair", "LLR-hair"); ENCODERS = ("PD", "DL", "DINO"); ENAME = {"PD": "PanDerm-L", "DL": "DermLIP PanDerm-B", "DINO": "DINOv2-L"}
A74I = 0.41724581836077657; HAIR_ENV = ("train", "val", "rev", "corr")


def row(kind, q, est, d=None, primary=False, **kw):
    r = {"label": "*", "kind": kind, "quantity": q, "estimate": float(est)}
    if d is not None:
        r["lo95"], r["hi95"], r["n_valid"] = lc.interval(d, 95)
        if primary: r["lo9917"], r["hi9917"], _ = lc.interval(d, LEVEL)
    return {**r, **kw}


def bin_auc(y, s, w=None):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


# ------------------------------------------------------------------ Part 1: the same recipe on the whole image
def whole_file(v): return PRIV / f"feats/HIBA_{v}_pd_whole.npy"


def whole_hashes(): return {p.relative_to(PRIV).as_posix(): lc.sha_file(p) for p in map(whole_file, ("clean",) + lc.POS)}


def whole_feats():
    """A74's Feats object whose 'masked' slot holds the view "whole"; lc.select_a1 / fit_a1 then give B1 with A74's code."""
    _, d = el.hiba_table(); M = {}
    for v in ("clean",) + lc.POS: nm = pd.read_csv(PRIV / f"feats/HIBA_{v}_names.csv", dtype=str).name.to_numpy(); assert (nm == d.image.to_numpy()).all(); M[v] = np.load(whole_file(v)); assert M[v].shape == (len(d), 2048)
    return lc.Feats({}, M, d)


def visible():
    s = pd.read_csv(el.HIBA / "visible_subset.csv", dtype={"image": str}); return set(s.image[s.keep].str.replace(r"\.\w+$", "", regex=True))


# ------------------------------------------------------------------ Part 2: link strength and assignment
def assign(ids, y, link, seed):
    """Training / validation: A74's own random number per image (the stream of env 'train_corr'), another threshold: P(disc | melanoma) = link, P(disc | other) = 1 - link."""
    from wtss.utils import stable_int
    return np.array([np.random.default_rng(stable_int("artifact_presence", i, int(t), seed, "train_corr")).random() < (link / 100 if t == 1 else round(1 - link / 100, 10)) for i, t in zip(ids, y)], bool)


def link_feats(M, d, link, seed):
    from wtss.synthetic import presence_vector
    d = d.copy(); i, y = d.image.tolist(), d.y.tolist(); d["pres_corr"] = assign(i, y, link, seed); d["pres_rev"] = presence_vector(i, y, seed, "test_rev"); return lc.Feats({}, M, d)


# ------------------------------------------------------------------ weights: raking
def shares(codes, k, w): return np.bincount(codes, w, minlength=k) / w.sum()


def cut_weights(w, lo, hi):
    """Cut at lo and hi times the mean; repeated until the cut holds for the mean of the cut weights too.  Returns weights with mean 1."""
    w = w / w.mean()
    for _ in range(1000):
        w = np.clip(w, lo, hi); u = w.mean()
        if abs(u - 1) < 1e-12: break
        w = w / u
    return w


def rake(margins, lo, hi, rounds=ROUNDS, tol=TOL):
    """Iterative proportional fitting in one group of images.  margins: [(codes, target shares)].  One round = one pass over the margins, then the cut at lo and hi times the mean.
    A category that no image has is left out of its target.  Returns (weights with mean 1, rounds used, largest remaining difference between a share and its target)."""
    n = len(margins[0][0]); w = np.ones(n); M = []
    for c, t in margins: c = np.asarray(c, int); t = np.where(np.bincount(c, minlength=len(t)) > 0, np.asarray(t, float), 0.0); M.append((c, t / t.sum()))
    err = max(np.abs(shares(c, len(t), w) - t).max() for c, t in M)
    if err <= tol: return w, 0, float(err)
    for r in range(1, rounds + 1):
        for c, t in M: s = shares(c, len(t), w); w = w * np.divide(t, s, out=np.zeros_like(t), where=s > 0)[c]
        w = cut_weights(w, lo, hi); err = max(np.abs(shares(c, len(t), w) - t).max() for c, t in M)
        if err <= tol: break
    return w, r, float(err)


def rw_all(m, A, y):
    """Inside each label every eligible artifact gets the frequency it has in the whole training set; label totals unchanged; cut at 20 times the mean."""
    used = m.VF.eligible(A, y); w = np.ones(len(y)); info = {"artifacts": list(map(int, used))}
    for c in (0, 1): i = np.flatnonzero(y == c); w[i], r, e = rake([(A[i, j], [1 - A[:, j].mean(), A[:, j].mean()]) for j in used], 0.0, 20.0); info[f"label {c}"] = {"rounds": r, "largest_difference": e, "largest_weight": float(w[i].max()), "effective_share": float(ess(w[i]) / len(i))}
    return w, info


def ess(w): w = np.asarray(w, float); return float(w.sum() ** 2 / (w ** 2).sum())


def four(y, hair): return 2 * np.asarray(y, int) + np.asarray(hair, int)


def equal_groups(g):
    n = np.bincount(g, minlength=4)
    if (n == 0).any(): raise ValueError("a label x hair group is empty")
    return len(g) / (4.0 * n[g])


def cut_groups(g, seed=SEED):
    """Row numbers with the four groups cut to the smallest, in row order."""
    n = np.bincount(g, minlength=4); r = np.random.default_rng(seed)
    if (n == 0).any(): raise ValueError("a label x hair group is empty")
    return np.sort(np.concatenate([r.choice(np.flatnonzero(g == k), n.min(), replace=False) for k in range(4)]))


# ------------------------------------------------------------------ weighted fits (PairHead's objective, start, solver and retry; only the weight of each image's loss changes)
def solve(m, h, x, y, sw, start=None):
    """PairHead.fit for single images with weights sw (mean 1).  sw = 1 repeats PairHead.fit bit for bit."""
    from scipy.optimize import minimize
    N_ = len(y); none = np.zeros((0, 3), int); sw = np.asarray(sw, float); assert sw.shape == (N_,) and np.isclose(sw.mean(), 1) and (sw >= 0).all()
    def f(p): v, g = h.objective(p, x, y, sw, none, N_); return v * N_, g * N_
    r = minimize(f, np.zeros((x.shape[1] + 1) * 2) if start is None else start, jac=True, method="L-BFGS-B", options=dict(maxiter=h.maxiter, ftol=h.ftol)); h.converged, h.n_iter, h.message = bool(r.success), int(r.nit), str(r.message)
    if not r.success and "ITERATIONS" in h.message.upper(): r = minimize(f, r.x, jac=True, method="L-BFGS-B", options=dict(maxiter=4 * h.maxiter, ftol=h.ftol)); h.converged, h.n_iter, h.message = bool(r.success), h.n_iter + int(r.nit), "retry: " + str(r.message)
    h.W = r.x.reshape(x.shape[1] + 1, 2); f(r.x); h.components = dict(h._last); h.used = []; return h


def fit_dro(m, h, x, y, g, updates=50, step=0.01):
    """Group DRO: groups start with equal weight; `updates` times: fit to the optimum (warm start), then q_g <- q_g exp(step x mean loss of group g); one last fit with the final weights."""
    n = np.bincount(g, minlength=4); q = np.full(4, .25); it = 0; p = None
    if (n == 0).any(): raise ValueError("a label x hair group is empty")
    for t in range(updates + 1):
        solve(m, h, x, y, len(y) * (q / n)[g], p); p = h.W.ravel().copy(); it += h.n_iter
        if t < updates: Z = x @ h.W[:-1] + h.W[-1]; ce = np.logaddexp(Z[:, 0], Z[:, 1]) - Z[np.arange(len(y)), y]; L = np.array([ce[g == k].mean() for k in range(4)]); q = q * np.exp(step * L); q /= q.sum()
    h.n_iter = it; h.q = q; h.group_loss = L; return h


def choose(m, fits):
    """fits {C: (head, validation AUROC)}: N0's selection rule (highest validation AUROC, ties to the smaller C, grid-failure rule)."""
    sc = {(0.0, C): v for C, (_, v) in fits.items()}; fails = {k: r for k in sc for r in [m.X.material_failure(fits[k[1]][0])] if r}; k, status, guard = m.X.guarded_select(sc, fails)
    c = {"C": None if k is None else k[1], "n_tried": len(sc), "n_failed_candidates": len(fails), "guard_fired": guard, "failed": [{"C": q[1], "reason": r} for q, r in fails.items()], "status": status}; g = {str(C): {"val": v, **m.X.fit_message(h)} for C, (h, v) in fits.items()}
    if k is None: return c, g, None
    c["val_auroc"] = sc[k]; return c, g, fits[k[1]][0]


def select_weighted(m, B, y, sw, V, yv, wv=None, dro=None):
    """The C grid for one weighted fit.  B, V: training and validation blocks.  Standardisation is N0's (unweighted, training images).  dro: group codes instead of weights."""
    prep = m.St._feat(B); fits = {}
    for C in CS: h = m.X.PairHead(C); h.stats, x = prep; h = solve(m, h, x, y, sw) if dro is None else fit_dro(m, h, x, y, dro); fits[C] = (h, bin_auc(yv, h.predict_proba(V)[:, 1], wv))
    c, g, h = choose(m, fits)
    if dro is not None and h is not None: c["dro_group_weights"] = list(map(float, h.q)); c["dro_group_loss"] = list(map(float, h.group_loss))
    return c, g, h


def select_llr(m, n0, V, yv, hair_v):
    """Last-layer retraining.  n0: the packed N0 classifier (fitted on the training set); its standardised features stay, a new linear layer is fitted on validation images only,
    on the four groups cut to equal size; C by five-fold cross-validation (stratified by group) there; ties to the smaller C."""
    from sklearn.model_selection import StratifiedKFold
    g = four(yv, hair_v); i = cut_groups(g); g, y = g[i], np.asarray(yv)[i]; size = int(np.bincount(g).min())
    if size < 5: raise ValueError(f"the smallest group has {size} validation images, fewer than the five folds")
    def head(C): h = m.X.PairHead(C); h.stats = list(zip(n0["mu_std"], n0["sd_std"])); return h
    x = head(1.0).features([b[i] for b in V]); K = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, g)); fits = {}
    for C in CS:
        v = []
        for a, b in K: h = solve(m, head(C), x[a], y[a], np.ones(len(a))); Z = x[b] @ h.W[:-1] + h.W[-1]; v.append(bin_auc(y[b], Z[:, 1] - Z[:, 0]))
        fits[C] = (solve(m, head(C), x, y, np.ones(len(y))), float(np.mean(v)))
    c, gr, h = choose(m, fits); c.update(validation_images_used=len(y), images_per_group=size); return c, gr, h


def fit_baseline(m, name, R, hair_v, n0):
    """(choice, grid, head) of one baseline.  R: training and validation rows of A75 / A77 (no test row); hair_v is read by LLR-hair only."""
    tr, va, y = R["tr"], R["va"], R["y"]; assert len(R["te"]) == 0; V = R["clean"](va); info = {}; hair = R["nat"][tr][:, 1]; g = four(y[tr], hair)
    if name == "LLR-hair": return select_llr(m, n0, V, y[va], hair_v)
    if name == "SUB-hair": q = tr[cut_groups(g)]; c, gr, h = select_weighted(m, R["clean"](q), y[q], np.ones(len(q)), V, y[va]); c["training_images"] = len(q); return c, gr, h
    if name == "RW-all": sw, info = rw_all(m, R["nat"][tr], y[tr])
    else: sw = equal_groups(g)
    c, gr, h = select_weighted(m, R["clean"](tr), y[tr], sw, V, y[va], dro=g if name == "DRO-hair" else None); c.update(weights=info or {"images_per_group": np.bincount(g, minlength=4).tolist()}, training_images=len(tr)); return c, gr, h


# ------------------------------------------------------------------ Part 4: hair balanced for source, lesion area, age, sex, body site
SITES = {"Head and neck": 0, "Trunk": 1, "Upper extremity": 2, "Lower extremity": 3}; VARS = ("source", "area", "age", "sex", "site"); BAL_MAX, ESS_MIN, W_LO, W_HI = 0.15, 0.25, 0.1, 10.0


def age_bin(a): a = pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(float); return np.where(np.isnan(a), 3, np.digitize(np.nan_to_num(a), (40, 60)))


def demographics(meta, ids):
    """Codes per image: age (0 below 40, 1 40-59, 2 60 and above, 3 unknown), sex (0 female, 1 male, 2 unknown), site (0-3, 4 other or unknown)."""
    q = meta.set_index("isic_id").reindex(list(ids)); return pd.DataFrame({"image": list(ids), "age": age_bin(q.age_approx.to_numpy()), "sex": q.sex.map({"female": 0, "male": 1}).fillna(2).astype(int).to_numpy(), "site": q.anatom_site_1.map(SITES).fillna(4).astype(int).to_numpy()})


def covariates(e, demo):
    """Codes of the five variables for the rows of one set; source and lesion-area bin come from A79's stratum."""
    s = e.stratum.astype(str).str.split("|", expand=True); q = demo.set_index("image").loc[e.image]; return pd.DataFrame({"source": pd.factorize(s[0], sort=True)[0], "area": s[1].astype(int).to_numpy(), "age": q.age.to_numpy(), "sex": q.sex.to_numpy(), "site": q.site.to_numpy()})


def balance_weights(e, X):
    """Inside each label, images with and without hair are raked to the label's pooled margins.  Each label x hair group keeps its total, so hair rates stay."""
    w = np.ones(len(e)); info = []; y, a = e.y.to_numpy(int), e.a.to_numpy(int)
    for c in (0, 1):
        p = y == c
        for h in (0, 1):
            i = np.flatnonzero(p & (a == h))
            if len(i) == 0: continue
            w[i], r, err = rake([(X[v].to_numpy()[i], np.bincount(X[v][p], minlength=X[v].max() + 1) / p.sum()) for v in VARS], W_LO, W_HI); info.append({"y": c, "hair": h, "images": len(i), "rounds": r, "largest_difference": err, "effective_images": ess(w[i])})
    return w, info


def differences(e, X, w):
    """Standardised difference (hair minus no hair) of every category of every variable inside each label; the denominator uses the unweighted shares."""
    R = []; y, a = e.y.to_numpy(int), e.a.to_numpy(int)
    for c in (0, 1):
        i, j = np.flatnonzero((y == c) & (a == 1)), np.flatnonzero((y == c) & (a == 0))
        for v in VARS:
            for k in np.unique(X[v][y == c]):
                b = (X[v] == k).to_numpy(); p1, p0 = b[i].mean() if len(i) else np.nan, b[j].mean() if len(j) else np.nan; sd = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2); q1, q0 = (np.average(b[z], weights=w[z]) if len(z) else np.nan for z in (i, j))
                R.append({"y": c, "variable": v, "category": int(k), "before": p1 - p0, "after": q1 - q0, "sd": sd})
    d = pd.DataFrame(R)
    for q in ("before", "after"): d[q] = np.where(d.sd > 0, d[q] / d.sd.where(d.sd > 0, 1), np.where(np.isclose(d[q], 0), 0.0, np.inf))
    return d.drop(columns="sd")


def balance_rule(sets):
    """sets {name: (rows, weights, differences)} of one fold: training and reversed test sets of both positions.  Returns the reasons for failing (empty = passes)."""
    bad = []
    for n, (e, w, d) in sets.items():
        x = float(d.after.abs().max())
        if not x <= BAL_MAX: bad.append(f"{n}: largest standardised difference {x:.2f}")
        if n.startswith("rev"):
            if ess(w) < ESS_MIN * len(e): bad.append(f"{n}: effective sample size {ess(w):.0f} of {len(e)}")
            if int(((e.y == 1) & (w > 0)).sum()) < 20: bad.append(f"{n}: fewer than 20 melanomas")
    return bad


def hair_files(enc): return H.FEATS if enc == "PD" else {v: [el.hair_file(enc, v)] for v in ("clean", "masked")}


def hair_store(enc, only=None): return H.Store.load(("clean", "masked"), only) if enc == "PD" else el.hair_store(enc, only)


# ------------------------------------------------------------------ analysis
def boot_weighted(unit, cols, n=H.N_BOOT, seed=H.SEED, chunk=250):
    """A77.Boot (Poisson weight per lesion group) with a fixed weight per image.  cols {key: (images, y, score, weight)}.  Weights of 1 give A77.Boot's numbers."""
    sys.path.insert(0, str(ROOT / "src")); from wtss.stats import _WeightedAUC
    ids = sorted({str(unit[i]) for c in cols.values() for i in c[0]}); pos = {u: j for j, u in enumerate(ids)}; F = {q: (np.array([pos[str(unit[i])] for i in im]), _WeightedAUC(np.asarray(y).astype(int), np.asarray(s, float)), np.asarray(w, float)) for q, (im, y, s, w) in cols.items()}
    pt = {q: bin_auc(y, s, w) for q, (im, y, s, w) in cols.items()}; g = np.random.default_rng(seed); D = {q: [] for q in cols}
    for b in range(0, n, chunk):
        B = min(chunk, n - b); W = g.poisson(1.0, size=(B, len(ids))).astype(np.float64); g.multinomial(1, np.ones(1), size=B)
        for q, (i, f, w) in F.items(): D[q].append(f(W[:, i] * w))
    return pt, {q: np.concatenate(v) for q, v in D.items()}


W_C = {"C1": ("With the disc outside, masking protected the classifier compared with the whole image", "No protection was shown, even with the disc outside", "Masking was worse with the disc outside"),
       "C2": ("With the disc inside, masking still helped", "With the disc inside, masking gave no benefit", "With the disc inside, masking made the classifier worse"),
       "C3": ("The effect was also present with a weaker link (70/30)", "The effect was not shown at 70/30", "The effect was reversed at 70/30"),
       "C4a": tuple(s.format("ISIC 2018") for s in ("Erasure was better than balancing all artifacts by weights in {}", "Erasure and balancing were not separated ({})", "Balancing was better than erasure ({})")),
       "C4b": tuple(s.format("ISIC 2019, bias 1") for s in ("Erasure was better than balancing all artifacts by weights in {}", "Erasure and balancing were not separated ({})", "Balancing was better than erasure ({})")),
       "C5": ("The hair effect remained after balancing age, sex and body site", "The hair effect was not shown after balancing", "The hair effect was reversed after balancing")}


def wording(test, r, failed_folds=0):
    if test == "C5" and failed_folds > 1: return f"No verdict: {failed_folds} of 5 folds failed the balance rule"
    return "No verdict (too few valid draws)" if r["n_valid"] < MIN_VALID else W_C[test][0 if r["lo9917"] > 0 else 2 if r["hi9917"] < 0 else 1]


def part1(boot, d, keep):
    """d: rows of A1-in, A1-out (A74, committed) and B1-in, B1-out.  C1, C2 and the descriptive rows, on all test images and on the visible discs."""
    R, F = [], []
    for name, q in (("all test images", d), ("discs at least half visible in both positions", d[d.image.isin(keep)])):
        z = el.disc_draws(boot, q); g = lambda S, m, c, v: S[(m, c, v)]; full = name == "all test images"; pt, D = z["point"], z["draws"]; kw = {"images": int(q.image.nunique()), "test_images": name}
        for t, c, v in (("C1", "out", "outside"), ("C2", "in", "inside")):
            f = lambda S: g(S, "auroc", f"A1-{c}", v) - g(S, "auroc", f"B1-{c}", v); r = row("primary" if full else "visible discs", f"{t}: AUROC(mask) - AUROC(whole image), disc {v} at training and test", f(pt), f(D), full, **kw); R.append({**r, "result": wording(t, r)} if full else r)
            if full: F += [{"label": "*", "part": "1", "fold": k, "quantity": r["quantity"], "value": a - b} for k, (a, b) in enumerate(zip(z["per_fold"][("auroc", f"A1-{c}", v)], z["per_fold"][("auroc", f"B1-{c}", v)]))]
        loss = lambda S, a: g(S, "auroc", a, "outside") - g(S, "auroc", a, "inside"); I = lambda S, x: loss(S, f"{x}1-in") - loss(S, f"{x}1-out")
        R += [row("loss", f"loss of {a}", loss(pt, a), loss(D, a), **kw) for a in ("A1-in", "A1-out", "B1-in", "B1-out")] + [row("interaction", "I of the whole-image classifier (B1)", I(pt, "B"), I(D, "B"), **kw), row("interaction", "I of the masked classifier (A1)", I(pt, "A"), I(D, "A"), **kw), row("interaction", "I(A1) - I(B1)", I(pt, "A") - I(pt, "B"), I(D, "A") - I(D, "B"), **kw)]
        R += [row({"auroc": "auroc", "bacc": "balanced accuracy at 0.5", "sensitivity": "sensitivity at 0.5", "specificity": "specificity at 0.5"}[k[0]], f"{k[1]}, {el.INV[k[2]]}", v, D[k], **kw) for k, v in pt.items()]
    return R, F


def part2(boot, frames):
    """frames {(link, seed): committed-style rows of A1-in and A1-out}.  90/10 with seed 0 must equal A74 before anything else is computed."""
    Z = {(90, 0): el.disc_draws(boot, frames[(90, 0)])}; e = Z[(90, 0)]["contrast"]["I"]
    if abs(e - A74I) > 1e-6: raise AssertionError(f"90/10, seed 0 gives {e}, A74 gave {A74I}: stop")
    Z.update({k: el.disc_draws(boot, d) for k, d in frames.items() if k != (90, 0)}); R, F = [], []
    for l in LINKS:
        for q, kind in (("I", "interaction"), ("loss A1-in", "loss"), ("loss A1-out", "loss")):
            v = [Z[(l, s)]["contrast"][q] for s in SEEDS]; r = row("primary" if (l, q) == (70, "I") else kind, ("C3: " if (l, q) == (70, "I") else "") + f"{q}, link {l}/{100 - l}, mean of five assignments", np.mean(v), np.mean([Z[(l, s)]["contrast_draws"][q] for s in SEEDS], 0), (l, q) == (70, "I"), smallest_seed=float(min(v)), largest_seed=float(max(v)), sd_over_seeds=float(np.std(v, ddof=1)))
            R.append({**r, "result": wording("C3", r)} if (l, q) == (70, "I") else r)
        F += [{"label": "*", "part": "2", "link": f"{l}/{100 - l}", "seed": s, "fold": k, "quantity": q, "value": float(x[q])} for s in SEEDS for k, x in enumerate(Z[(l, s)]["contrast_per_fold"]) for q in ("I", "loss A1-in", "loss A1-out")]
    return [r for r in R if r["kind"] == "primary"] + [r for r in R if r["kind"] != "primary"], F


def trap_rows(test, pt, D, arms, bench):
    """Means of five splits: N1 - RW-all (primary), every arm, N1 and T4 minus each baseline."""
    M = lambda S, a: np.mean([S[(a, k)] for k in range(1, 6)], 0); kw = {"benchmark": bench}; f = lambda S, a, b: M(S, a) - M(S, b); r = row("primary", f"{test}: N1 (erasure alone) - RW-all, mean of five splits", f(pt, "N1", "RW-all"), f(D, "N1", "RW-all"), True, **kw); R = [{**r, "result": wording(test, r)}]
    R += [row("auroc", f"{a}, mean of five splits", M(pt, a), M(D, a), **kw) for a in arms] + [row("contrast", f"{a} - {b}, mean of five splits", f(pt, a, b), f(D, a, b), **kw) for a in ("N1", "T4") for b in arms if b in BASELINES and (a, b) != ("N1", "RW-all")] + [row("contrast", f"{b} - N0, mean of five splits", f(pt, b, "N0"), f(D, b, "N0"), **kw) for b in arms if b in BASELINES]
    R += [row("auroc per split", f"{a}, split {k}", pt[(a, k)], D[(a, k)], **kw) for a in arms for k in range(1, 6)] + [row("contrast per split", f"N1 - RW-all, split {k}", pt[("N1", k)] - pt[("RW-all", k)], D[("N1", k)] - D[("RW-all", k)], **kw) for k in range(1, 6)]; return R


def part3_2018(d, n=10_000):
    """A75's estimator: one multinomial weight per unique image, shared by splits and methods."""
    import cp_score as A75; from wtss.stats import _WeightedAUC; arms = [a for a in ("N0", "N1", "T4") + BASELINES if a in set(d.model)]; G = {k: g for k, g in d.groupby(["model", "split"], sort=False)}; ref = {k: G[("N0", k)].reset_index(drop=True) for k in range(1, 6)}; col = {}
    for a in arms:
        for k in ref: g = G[(a, k)].set_index("image").loc[ref[k].image]; assert len(G[(a, k)]) == len(g) == len(ref[k]) and (g.label.to_numpy() == ref[k].label.to_numpy()).all(); col[(a, k)] = g.score.to_numpy(float)
    ids = np.concatenate([ref[k].image for k in ref]); off = np.cumsum([0] + [len(ref[k]) for k in ref]); fn = {q: _WeightedAUC(ref[q[1]].label.to_numpy().astype(int), s) for q, s in col.items()}; D = {q: [] for q in col}
    for w in A75.bench().weights(ids, n, A75.SEED):
        for q, f in fn.items(): D[q].append(f(w[:, off[q[1] - 1]:off[q[1]]]))
    return trap_rows("C4a", {q: bin_auc(ref[q[1]].label, s) for q, s in col.items()}, {q: np.concatenate(v)[-n:] for q, v in D.items()}, arms, "ISIC 2018")


def part3_2019(d, n=N.N_BOOT):
    """A77's estimator: Poisson weight per lesion group, shared by splits and methods."""
    import n19_run as A77; u = dict(zip(d.image, "g" + d.group.astype(str).str.zfill(7))); arms = [a for a in ("N0", "N1", "T4") + BASELINES if a in set(d.model)]; pt, D, _ = A77.Boot(u, n).run({(a, k): (tuple(g.image), g.label.to_numpy(), g.score.to_numpy()) for (a, k), g in d.groupby(["model", "split"], sort=False)}); return trap_rows("C4b", pt, D, arms, "ISIC 2019, bias 1")


def from_draws(Z):
    """C5, the interactions, losses and contrasts again from the committed fold means (first number: the estimate; then the draws), without any weight per image."""
    R = []
    for enc in ENCODERS:
        for (q, v), d in zip(el.hair_contrasts(lambda a, t, s: Z[(enc, a, t, s)][0]).items(), el.hair_contrasts(lambda a, t, s: Z[(enc, a, t, s)][1:]).values()): R.append({"encoder": ENAME[enc], "quantity": q, "estimate": float(v), **dict(zip(("lo95", "hi95", "n_valid"), lc.interval(d, 95))), **dict(zip(("lo9917", "hi9917"), lc.interval(d, LEVEL)[:2]))})
    return R


def part4(frames, weight, failed, n=H.N_BOOT):
    """frames {encoder: rows of M0 and N0 on the reversed and correlated test sets}; weight {(fold, set): Series image -> weight}; failed: folds that failed the balance rule."""
    R, F, keep = [], [], {}
    for enc, d in frames.items():
        C, u = el.hair_frames(d); C = {q: (*c, weight[(q[2], q[3])].loc[list(c[0])].to_numpy()) for q, c in C.items() if q[3] != "clean"}; pt, D = boot_weighted(u, C, n); me = lambda z: (lambda a, t, s: np.mean([z[(a, t, k, s)] for k in range(5)], 0)); p, q = el.hair_contrasts(me(pt)), el.hair_contrasts(me(D)); kw = {"encoder": ENAME[enc]}; i, j = "I = interaction of M0", "I of N0"
        r = row("primary" if enc == "PD" else "interaction", ("C5: " if enc == "PD" else "") + i, p[i], q[i], enc == "PD", **kw); R.append({**r, "result": wording("C5", r, len(failed))} if enc == "PD" else r); R += [row("interaction", j, p[j], q[j], **kw), row("interaction", "I(M0) - I(N0)", p[i] - p[j], q[i] - q[j], **kw)] + [row("loss" if k.startswith("loss") else "contrast", k, v, q[k], **kw) for k, v in p.items() if k not in (i, j)]
        R += [row("weighted auroc", f"{a}, trained {t}, {s}", me(pt)(a, t, s), me(D)(a, t, s), **kw) for a in el.ARMS for t in H.POSITIONS for s in H.TEST_SETS if s != "clean"]
        F += [{"label": "*", "part": "4", "encoder": ENAME[enc], "fold": k, "quantity": m, "value": float(v)} for k in range(5) for m, v in el.hair_contrasts(lambda a, t, s: pt[(a, t, k, s)]).items()]; keep.update({(enc, a, t, z): np.r_[me(pt)(a, t, z), me(D)(a, t, z)] for a in el.ARMS for t in H.POSITIONS for z in H.TEST_SETS if z.startswith("rev")})
    return R, F, keep
