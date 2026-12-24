"""A86 (docs/extensions/matched_whole_20261224/PROTOCOL.md): shared code.  New here: the whole-view twin of A1 (same arm, other view), erasure alone and weights alone on T0's rows, the analysis.
Reused unchanged: ablate.Arm("A1"), stages.a8_sets / fit8 (T0), x1.fit_c (C2), core.leace_dxd through cm.erasure, fc.solve and cm.rake_labels (A83's raking), A84's sets, boot.FoldBoot's draws."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path.insert(0, str(EXT / "combined_method")); import cm, cm_sets as Q
assert Path(cm.__file__).resolve() == EXT / "combined_method/cm.py" and Path(Q.__file__).resolve() == EXT / "combined_method/cm_sets.py"
fc, lc, N, fo = cm.fc, cm.lc, cm.N, cm.fo; ROOT = lc.ROOT; BRANCH = lc.BRANCH; POS = lc.POS; VIEWS = cm.VIEWS
DOC = ROOT / "docs/extensions/matched_whole_20261224"; RES = ROOT / "results/extensions/matched_whole_20261224"; PRED = ROOT / "results/predictions/A86_matched_whole"; PRIV = Path(os.environ.get("MW_PRIV", "/workspace/data/matched_whole"))
SETS = ("BCN20000", "PAD", "HAM10000"); TITLE = {"BCN20000": "BCN20000", "PAD": "PAD-UFES-20", "HAM10000": "HAM10000"}; ABL = {"BCN20000": "bcn", "PAD": "pad", "HAM10000": "ham"}; OTHER = ("BCN20000", "PAD")          # OTHER: sets whose classifiers are also tested at the other position
SEED, B, MIN_VALID, LEVEL = 20261224, 10_000, 9_900, 100 * (1 - .05 / 6); CS = (0.3, 1.0, 3.0, 10.0, 30.0); ALPHAS = lc.ALPHAS; COND = {"clean": "unmodified", "inside": "disc inside", "outside": "disc outside"}; VISIBLE = ", visible disc subset"
SHORT = {"inside": "in", "outside": "out"}


# ------------------------------------------------------------------ Part 1: one view of 2,048 columns
class View:
    """Features of one view ("masked" or "whole") by image name and version; clean for every image, a disc version for the images that carry the disc in some set."""
    def __init__(self, s, view):
        n = json.load(open(PRIV / "names.json"))[s]; self.F = {v: np.load(PRIV / f"feats/{s}_{v}_pd_{view}.npy") for v in VIEWS}; self.p = {v: {i: j for j, i in enumerate(n[v])} for v in VIEWS}; assert all(self.F[v].shape == (len(n[v]), 2048) for v in VIEWS)

    def get(self, v, ids): X = self.F[v][[self.p[v][str(i)] for i in ids]].astype(np.float64); assert np.isfinite(X).all(); return X


def one_view(V, ids, pres, v):
    """Rows of one set: unmodified, and version v for the rows that carry the disc.  Returned as ablate.Arm's block list (arm A1 reads the first 2,048 columns of block 5)."""
    ids = np.asarray(ids); X = V.get("clean", ids)
    if v != "clean":
        pres = np.asarray(pres, bool); assert pres.shape == ids.shape
        if pres.any(): X[pres] = V.get(v, ids[pres])
    return [None] * 4 + [X]


def fit_view(m, V, R, v, alpha, C):
    """ablate.Arm("A1") on the training rows, disc at v on the rows of the training link."""
    t = R["tr"]; return m.A.Arm("A1", alpha, C).fit(one_view(V, np.asarray(R["ids"])[t], R["pres_tr"], v), R["y"][t])


def pick(m, scores, fails):
    """A1's rule: highest validation score, ties to the smaller alpha (or lambda), then the smaller C; a failed setting is excluded; no usable setting: the arm is reported as failed."""
    k = m.X.select_valid(scores, list(fails)); return k, "ok" if k is not None else f"failed: no usable setting ({len(fails)} of {len(scores)})"


def select_view(m, V, R, v):
    """Grid, metric and ties of A1: validation AUROC with the disc at the training position."""
    va = R["va"]; Bv = one_view(V, np.asarray(R["ids"])[va], R["pres_va"], v); sc, fails, rep, H = {}, {}, {}, {}
    for a in ALPHAS:
        for c in CS:
            h = fit_view(m, V, R, v, a, c); sc[(a, c)] = m.VF.score("auroc", R["y"][va], h.predict_proba(Bv)); mf = m.X.material_failure(h); H[(a, c)] = h; rep[f"{a}|{c}"] = {"val": sc[(a, c)], **m.X.fit_message(h), "material_failure": mf}
            if mf: fails[(a, c)] = mf
    k, status = pick(m, sc, fails); out = {"alpha": k and k[0], "C": k and k[1], "status": status, "n_tried": len(sc), "failed": [{"alpha": a, "C": c, "reason": r} for (a, c), r in fails.items()]}
    if k is not None: out["val_auroc"] = sc[k]
    return out, rep, H.get(k)


def pack_view(m, h, Bv):
    """An ablate.Arm("A1") as a packed classifier (cm.predict): the block weight goes into the coefficients."""
    p = h.m; W = np.asarray(p.weights, float).reshape(-1, 2).copy(); assert W.shape[0] == 2049 and len(p.w) == 1; W[:-1] *= p.w[0]; P = cm.pack(p.stats, W, None, []); assert np.abs(cm.predict(m, P, [Bv[4]]) - h.predict_proba(Bv)).max() < 1e-12; return P


# ------------------------------------------------------------------ Part 2: T0's rows, one remedy at a time
def t0_labels(R):
    """The artifact labels of T2 on T0's rows: disc present or not, then the natural labels (BCN20000)."""
    nat = np.asarray(R["nat"])[R["tr"]]; return np.c_[np.asarray(R["pres_tr"], int), nat] if nat.shape[1] else np.asarray(R["pres_tr"], int)[:, None]


def fit_t0(m, S, A, arm, settings=CS):
    """S: one element of stages.a8_sets (T0's rows and validation sets).  E0: within-class LEACE fitted on T0's rows; R0: A83's raking weights; T0: neither.  {C: (validation AUROC per position, classifier, packed)}, info."""
    B, y = S["t0"]; info = {}; e, w = None, np.ones(len(y))
    if arm == "E0": e, info["erased"] = cm.erasure(m, B, y, A); info["erased"] = list(map(int, info["erased"]))
    if arm == "R0": w, info["weights"] = cm.rake_labels(m, A, y)
    B = cm.apply(e, B); stats, x = m.St._feat(B); V = {v: cm.apply(e, S["val"][v][0]) for v in POS}; out = {}
    for c in settings:
        h = m.X.PairHead(c); h.stats = stats; fc.solve(m, h, x, y, w); out[c] = ({v: cm.auc(S["val"][v][1], h.predict_proba(V[v])[:, 1]) for v in POS}, h, cm.pack(stats, h.W, e, info.get("erased", [])))
    return out, info


def select_t0(m, S, A, arm):
    """T0's rule: mean of the validation AUROC with the disc inside and outside."""
    F, info = fit_t0(m, S, A, arm); sc = {(0.0, c): float(np.mean([q[0][v] for v in POS])) for c, q in F.items()}; fails = {(0.0, c): f for c, q in F.items() if (f := m.X.material_failure(q[1]))}; k, status = pick(m, sc, fails)
    out = {"C": k and k[1], "status": status, "n_tried": len(sc), "failed": [{"C": c, "reason": r} for (_, c), r in fails.items()], **info}
    if k is not None: out["val_mean_auroc"] = sc[k]
    return out, {str(c): {"val": q[0], "mean": sc[(0.0, c)], **m.X.fit_message(q[1]), "material_failure": fails.get((0.0, c))} for c, q in F.items()}, F[k[1]][2] if k is not None else None


# ------------------------------------------------------------------ analysis, from per-image rows only
def interval(d, level): return lc.interval(d, level)


def row(s, part, kind, q, est, d, primary=False, **k):
    r = {"label": "*", "set": s, "part": part, "kind": kind, "quantity": q, "estimate": float(est)}; r["lo95"], r["hi95"], r["n_valid"] = interval(d, 95)
    if primary: r["lo9917"], r["hi9917"], _ = interval(d, LEVEL); r["result"] = "no verdict (too few valid draws)" if r["n_valid"] < MIN_VALID else "above 0" if r["lo9917"] > 0 else "below 0" if r["hi9917"] < 0 else "includes 0"
    return {**r, **k}


def draws(boot, d, n=B):
    """d: rows split, model, test_condition, image, label, group, score.  Mean of the split AUROCs with equal weight: {(model, condition): estimate}, {...: draws}, {...: per split}; one set of draws (groups within splits) for all."""
    ks = sorted(d.split.unique()); ref = None; P = {}
    for q, g in d.groupby(["model", "test_condition"], sort=False):
        L = [g[g.split == k].sort_values("image", kind="stable") for k in ks]; key = [z[["image", "label", "group"]].astype(str).to_numpy() for z in L]; assert all(len(z) and z.image.is_unique for z in L), q
        if ref is None: ref, folds = key, [(z.label.to_numpy().astype(int), z.group.to_numpy()) for z in L]
        assert all(a.shape == b.shape and (a == b).all() for a, b in zip(ref, key)), f"rows differ: {q}"; P[q] = [np.c_[1 - z.score.to_numpy(float), z.score.to_numpy(float)] for z in L]
    F = boot.FoldBoot(folds, B=n, seed=SEED); pt, D, S = {}, {}, {}
    for q, p in P.items(): S[q] = [float(boot.metrics_w(y, x, None, ("auroc",))["auroc"][0]) for (y, _), x in zip(folds, p)]; pt[q] = float(np.mean(S[q])); D[q] = np.mean([boot.metrics_w(y, x, W, ("auroc",))["auroc"].cpu().numpy() for (y, _), x, W in zip(folds, p, F.W)], 0)
    return pt, D, S


def part1(boot, s, d):
    """Family M and its descriptive rows.  Rows whose condition ends with VISIBLE are the visible-disc subset."""
    d = d[d.model.str.match(r"[AB]1-")]; sub = d.test_condition.str.endswith(VISIBLE); R = []
    for tag, q in (("all test images", d[~sub]), ("discs at least half visible at both positions", d[sub].assign(test_condition=lambda z: z.test_condition.str.replace(VISIBLE, "", regex=False)))):
        full = tag == "all test images"; pt, D, S = draws(boot, q); kw = {"test_images": tag, "images": int(q.image.nunique())}
        for v in POS:
            a, b = (f"A1-{SHORT[v]}", COND[v]), (f"B1-{SHORT[v]}", COND[v]); r = row(s, 1, "primary" if full else "visible discs", f"mask - whole image, disc {v}", pt[a] - pt[b], D[a] - D[b], full, position=v, mask=pt[a], whole_image=pt[b], **kw)
            if full: r["mask_unmodified"] = pt[(a[0], "unmodified")]; r["wording"] = wording_m(TITLE[s], v, r)
            R.append(r)
        if full:
            for v in POS: a, b = (f"A1-{SHORT[v]}", "unmodified"), (f"B1-{SHORT[v]}", "unmodified"); R.append(row(s, 1, "contrast", f"mask - whole image, trained with the disc {v}, unmodified test images", pt[a] - pt[b], D[a] - D[b], **kw))
        if full and s in OTHER:
            loss = lambda X, a: X[(a, COND["outside"])] - X[(a, COND["inside"])]; I = lambda X, k: loss(X, f"{k}1-in") - loss(X, f"{k}1-out")
            R += [row(s, 1, "loss", f"loss of {a} (disc outside - disc inside)", loss(pt, a), loss(D, a), **kw) for a in ("A1-in", "A1-out", "B1-in", "B1-out")] + [row(s, 1, "interaction", "I of the whole image (B1)", I(pt, "B"), I(D, "B"), **kw), row(s, 1, "interaction", "I of the mask (A1)", I(pt, "A"), I(D, "A"), **kw), row(s, 1, "interaction", "I(A1) - I(B1)", I(pt, "A") - I(pt, "B"), I(D, "A") - I(D, "B"), **kw)]
        R += [row(s, 1, "auroc", f"{q_[0]}, {q_[1]}", v, D[q_], **kw) for q_, v in pt.items()]
        if full: R += [{"label": "*", "set": s, "part": 1, "kind": "per split", "quantity": f"{q_[0]}, {q_[1]}", "split": k, "estimate": x} for q_, v in S.items() for k, x in zip(sorted(q.split.unique()), v)]
    return R


ARMS2 = {"T0": "T0", "E0": "erasure alone", "R0": "reweighting alone", "C2": "balanced single view", "T4": "T4"}


def part2(boot, s, d):
    """Family R: the worse position is found again in every draw for every classifier."""
    d = d[d.model.isin(list(ARMS2))]; assert not d.test_condition.str.endswith(VISIBLE).any(); pt, D, S = draws(boot, d); arms = [a for a in ARMS2 if (a, "unmodified") in pt]; W = lambda X, a: np.minimum(X[(a, COND["inside"])], X[(a, COND["outside"])]); R = []; kw = {"images": int(d.image.nunique())}
    at = {**{"worse position": W}, **{COND[v]: (lambda X, a, v=v: X[(a, COND[v])]) for v in ("inside", "outside", "clean")}}; pairs = [("E0", "T0"), ("R0", "T0"), ("R0", "E0"), ("E0", "C2"), ("R0", "C2"), ("E0", "T4"), ("R0", "T4")]
    for t, f in at.items():
        for a, b in pairs:
            if a in arms and b in arms:
                p = t == "worse position" and b == "T0"; r = row(s, 2, "primary" if p else "contrast", f"{a} - {b}, {t}", f(pt, a) - f(pt, b), f(D, a) - f(D, b), p, first=float(f(pt, a)), second=float(f(pt, b)), **kw); R.append({**r, "wording": wording_r(TITLE[s], a, r)} if p else r)
        R += [row(s, 2, "auroc", f"{a}, {t}", f(pt, a), f(D, a), **kw) for a in arms]
    return [r for r in R if r["kind"] == "primary"] + [r for r in R if r["kind"] != "primary"] + [{"label": "*", "set": s, "part": 2, "kind": "per split", "quantity": f"{q[0]}, {q[1]}", "split": k, "estimate": x} for q, v in S.items() for k, x in zip(sorted(d.split.unique()), v)]


# ------------------------------------------------------------------ registered wording (section 4)
def wording_m(title, v, r):
    t = r["result"]
    if t.startswith("no verdict"): return t
    if v == "outside": return f"disc outside: the claim that masking protects is {'kept' if t == 'above 0' else 'not kept'} for {title}"
    if t == "above 0": return f"In {title}, masking still helped with the disc on the lesion" + (", although it lost most of its discrimination" if r["mask"] <= r["mask_unmodified"] - .10 else "")
    return f"In {title}, " + ("no benefit of masking was shown" if t == "includes 0" else "masking was worse than the whole image")


def wording_r(title, arm, r):
    n = {"E0": "Erasure", "R0": "Reweighting"}[arm]; t = r["result"]; return t if t.startswith("no verdict") else f"{n} alone also reduced the harm of the disc in {title}" if t == "above 0" else f"{n} alone was not shown to help in {title}" if t == "includes 0" else f"{n} alone made it worse in {title}"


def overall(R):
    """The two rules that need all data sets."""
    P = [r for r in R if r["kind"] == "primary"]; i = {r["set"]: r["result"] for r in P if r["part"] == 1 and r["position"] == "inside"}; up = {a: [r["set"] for r in P if r["part"] == 2 and r["quantity"].startswith(a) and r["result"] == "above 0"] for a in ("E0", "R0")}
    return {"tests": len(P), "masking_gave_no_benefit_stays_a_general_statement": len(i) == len(SETS) and "above 0" not in i.values() and not any(x.startswith("no verdict") for x in i.values()), "disc_inside_by_set": i, "sets_where_the_remedy_alone_is_above_T0": up, "heading_balanced_copies_vs_erasure_is_changed": any(len(x) >= 2 for x in up.values())}
