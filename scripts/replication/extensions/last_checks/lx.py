"""A88 (docs/extensions/last_checks_20261224/PROTOCOL.md, version 2): shared code.  New here: the disc without a link, the store that adds its missing features, the three analyses and the wording.
Reused unchanged: A83's link_feats / assign (fc) and lc.select_a1 (Part 1), A86's one_view and draws (mw; Parts 1 and 3), A87's refit and its two bootstraps (rt; Part 4)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; EXT = HERE.parent; sys.path[:0] = [str(EXT / "matched_whole"), str(EXT / "retune_isic")]; import mw, rt
assert Path(mw.__file__).resolve() == EXT / "matched_whole/mw.py" and Path(rt.__file__).resolve() == EXT / "retune_isic/rt.py"
cm, fc, lc, N, fo, ROOT, BRANCH, POS, VIEWS, COND, SHORT = mw.cm, mw.fc, mw.lc, mw.N, mw.fo, mw.ROOT, mw.BRANCH, mw.POS, mw.VIEWS, mw.COND, mw.SHORT; Q, el = mw.Q, fc.el
DOC = ROOT / "docs/extensions/last_checks_20261224"; RES = ROOT / "results/extensions/last_checks_20261224"; PRED = ROOT / "results/predictions/A88_last_checks"; PRIV = Path(os.environ.get("LX_PRIV", "/workspace/data/last_checks"))
SEED, N_BOOT, MIN_VALID, LEVEL = 20261224, 10_000, 9_900, 100 * (1 - .05 / 4); LINKS, SEEDS, PRIMARY = fc.LINKS, fc.SEEDS, (60, 70); SMALL_C = (0.01, 0.03, 0.1); ALL_C = SMALL_C + tuple(rt.CS); ARMS4 = rt.EVERY; CLF = ("A1-in", "A1-out", "B1-in", "B1-out")
SETS3 = ("HIBA",) + mw.SETS; TITLE = {"HIBA": "HIBA", **mw.TITLE}; NOLINK = {v: f"disc {v}, no link to the label" for v in POS}; HIBA_SPLITS = tuple(range(lc.K_FOLDS)); UNBIASED = "unbiased test"
splits_of = lambda s: HIBA_SPLITS if s == "HIBA" else Q.SPLITS[s]


# ------------------------------------------------------------------ the disc without a link (Part 3)
def unlinked(names):
    """Disc or no disc for each photograph: a fair coin whose seed is the hash of the image name (without the file ending).  The label is not an input."""
    from wtss.utils import stable_int
    return np.array([np.random.default_rng(stable_int("a88_disc_without_a_link", Path(str(i)).stem)).random() < .5 for i in names], bool)


class View(mw.View):
    """A86's features of one view plus this study's disc features of test images that carried no disc before."""
    def __init__(self, s, view):
        super().__init__(s, view); n = json.load(open(PRIV / "names.json"))[s]["new"]
        for v in POS:
            X = np.load(PRIV / f"feats/{s}_{v}_pd_{view}.npy")[:len(n)]; assert X.shape == (len(n), 2048) and not set(n) & set(self.p[v]); k = len(self.F[v]); self.F[v] = np.concatenate([self.F[v], X]); self.p[v].update({i: k + j for j, i in enumerate(n)})


# ------------------------------------------------------------------ rows
def result(lo, hi, n): return "no verdict (too few valid draws)" if n < MIN_VALID else "above 0" if lo > 0 else "below 0" if hi < 0 else "includes 0"


def row(part, kind, q, est, d, primary=False, **kw):
    r = {"label": "*", "part": part, "kind": kind, "quantity": q, "estimate": float(est)}; r["lo95"], r["hi95"], r["n_valid"] = lc.interval(d, 95)
    if primary: r["lo9875"], r["hi9875"], _ = lc.interval(d, LEVEL); r["result"] = result(r["lo9875"], r["hi9875"], r["n_valid"])
    return {**r, **kw}


def link_name(l): return f"{l}/{100 - l}"


def part1(boot, d, n=N_BOOT):
    """d: rows split (fold), model (A1-in ... B1-out), link, seed, test_condition (the training position), image, label, group, score.  All links and assignments share one set of draws."""
    d = d.assign(model=d.model + "|" + d.link.astype(str) + "|" + d.seed.astype(str)); pt, D, S = mw.draws(boot, d, n); c = lambda X, a, v, l, s: X[(f"{a}-{SHORT[v]}|{l}|{s}", COND[v])]; R, F = [], []
    def spread(f): x = [float(f(s)) for s in SEEDS]; return dict(smallest_assignment=min(x), largest_assignment=max(x), sd_over_assignments=float(np.std(x, ddof=1)))
    for l in LINKS:
        g = {}
        for v in POS:
            me = lambda X, a: np.mean([c(X, a, v, l, s) for s in SEEDS], 0); p = l in PRIMARY; kw = dict(link=link_name(l), position=v); g[v] = (me(pt, "A1") - me(pt, "B1"), me(D, "A1") - me(D, "B1"))
            r = row(1, "primary" if p else "contrast", f"W: mask - whole image, link {link_name(l)}, disc {v}", *g[v], p, mask=float(me(pt, "A1")), whole_image=float(me(pt, "B1")), **spread(lambda s: c(pt, "A1", v, l, s) - c(pt, "B1", v, l, s)), **kw); R.append({**r, "wording": wording_w(l, v, r["result"])} if p else r)
            R += [row(1, "auroc", f"{t}, link {link_name(l)}, disc {v}", me(pt, a), me(D, a), **spread(lambda s, a=a: c(pt, a, v, l, s)), **kw) for a, t in (("A1", "mask"), ("B1", "whole image"))]
            F += [{"label": "*", "part": 1, "kind": "per assignment", "quantity": "mask - whole image", "assignment": s, "estimate": float(c(pt, "A1", v, l, s) - c(pt, "B1", v, l, s)), "mask": float(c(pt, "A1", v, l, s)), "whole_image": float(c(pt, "B1", v, l, s)), **kw} for s in SEEDS]
        z = lambda s: (c(pt, "A1", "outside", l, s) - c(pt, "B1", "outside", l, s)) - (c(pt, "A1", "inside", l, s) - c(pt, "B1", "inside", l, s)); R.append(row(1, "gain difference", f"gain of the mask outside minus inside, link {link_name(l)}", g["outside"][0] - g["inside"][0], g["outside"][1] - g["inside"][1], **spread(z), link=link_name(l)))
    return sorted(R, key=lambda r: r["kind"] != "primary"), F


def wording_w(l, v, res):
    if res.startswith("no verdict"): return res
    if v == "outside": return "Masking also protected at weaker links" if res == "above 0" else f"no protection was shown at {link_name(l)}" if res == "includes 0" else f"masking was worse than the whole image at {link_name(l)}"
    return f"At {link_name(l)}, masking helped slightly even with the disc on the lesion" if res == "above 0" else f"no benefit of masking with the disc inside at {link_name(l)}" + (" (worse than the whole image)" if res == "below 0" else "")


def verdict1(R):
    P = {(r["link"], r["position"]): r for r in R if r["kind"] == "primary"}; assert len(P) == 4; i = {l: P[(link_name(l), "inside")]["result"] for l in PRIMARY}; o = {l: P[(link_name(l), "outside")]["result"] for l in PRIMARY}
    none = all(x in ("includes 0", "below 0") for x in i.values()); return {"tests": 4, "inside": "Masking gave no benefit with the disc inside at weaker links either" if none else "; ".join(wording_w(l, "inside", x) for l, x in i.items()), "abstract and conclusions keep the limit to a strong link": any(x == "above 0" for x in i.values()),
        "outside": "Masking also protected at weaker links" if all(x == "above 0" for x in o.values()) else "; ".join(wording_w(l, "outside", x) for l, x in o.items())}


def part3(boot, s, d, n=N_BOOT):
    """d: rows of A1-in ... B1-out: the committed ones (unmodified; disc with the reversed link) and the new test without a link.  Descriptive only."""
    pt, D, S = mw.draws(boot, d, n); kw = dict(set=s, images=int(d.image.nunique())); R = [row(3, "auroc", f"{a}, {t}", v, D[(a, t)], **kw) for (a, t), v in pt.items()]
    for a in CLF:
        for v in POS: x, y = (a, NOLINK[v]), (a, "unmodified"); R.append(row(3, "cost", f"{a}: {NOLINK[v]} - unmodified", pt[x] - pt[y], D[x] - D[y], **kw))
    for t in POS:
        for v in POS: x, y = (f"A1-{SHORT[t]}", NOLINK[v]), (f"B1-{SHORT[t]}", NOLINK[v]); R.append(row(3, "contrast", f"mask - whole image, trained with the disc {t}, {NOLINK[v]}", pt[x] - pt[y], D[x] - D[y], **kw))
    return R, [{"label": "*", "part": 3, "kind": "per split", "set": s, "quantity": f"{a}, {t}", "split": k, "estimate": e} for (a, t), z in S.items() for k, e in zip(sorted(d.split.unique()), z)]


def part4_small(bench, G, n=N_BOOT):
    """G {(name, split, 0): rows}: N1 and RW-all at every C (new: 0.01, 0.03, 0.1; A87: 0.3 to 30), and A87's "N0 | new", which only fixes the image order.  A87's estimator, seed and draws."""
    pt, D = (rt.draws_2018 if bench == "2018" else rt.draws_2019)(G, n); have = lambda a, c: all((f"{a} | C={c:g}", k) in pt for k in rt.SPLITS); M = lambda X, a, c: np.mean([X[(f"{a} | C={c:g}", k)] for k in rt.SPLITS], 0); R = []; kw = {"benchmark": rt.BENCH[bench]}
    for c in ALL_C:
        x = dict(C=c, source="A88" if c in SMALL_C else "A87", **kw); R += [row(4, "every C", f"{a}, C = {c:g}", M(pt, a, c), M(D, a, c), **x) if have(a, c) else {"label": "*", "part": 4, "kind": "every C", "quantity": f"{a}, C = {c:g}", "result": "failed: not fitted in every split", **x} for a in ARMS4]
        if all(have(a, c) for a in ARMS4): R.append(row(4, "contrast", f"RW-all - N1, C = {c:g}", M(pt, "RW-all", c) - M(pt, "N1", c), M(D, "RW-all", c) - M(D, "N1", c), **x))
    return R, [{"label": "*", "part": 4, "kind": "per split", "quantity": a.replace(" | C=", ", C = "), "split": k, "estimate": float(v), **kw} for (a, k), v in sorted(pt.items()) if "| C=" in a]


def part4_unbiased(d, n=N_BOOT):
    """N0, N1 and RW-all of A87 (ISIC 2019, bias 1, split 1) on the unbiased test; one Poisson weight per lesion group (A77's bootstrap)."""
    import n19_run as A77; u = dict(zip(d.image, "g" + d.group.astype(int).astype(str).str.zfill(7))); pt, D, _ = A77.Boot(u, n, SEED).run({a: (tuple(g.image), g.label.to_numpy(), g.score.to_numpy(float)) for a, g in d.groupby("model", sort=False)}); kw = {"benchmark": "ISIC 2019, unbiased test", "images": int(d.image.nunique())}
    r = row(4, "unbiased contrast", "RW-all - N1, unbiased test", pt["RW-all"] - pt["N1"], D["RW-all"] - D["N1"], **kw); r["result"] = result(r["lo95"], r["hi95"], r["n_valid"]); r["wording"] = "also on an unbiased test" if r["result"] == "above 0" else f"on an unbiased test the interval of reweighting minus erasure {'is below 0' if r['result'] == 'below 0' else 'includes 0'}; said beside the main result"
    return [r] + [row(4, "unbiased auroc", f"{a}, unbiased test", pt[a], D[a], **kw) for a in rt.ARMS["2019"]]
