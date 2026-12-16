"""A73 Step 1b (descriptive): PAD-UFES-20 location test, E5 protocol with validation in the training environment (P27's split, masks,
disc placements, presence seed 0; locprep.py).  Binary task (malignant).  Arms:
  v23  - DermFM-Zero blocks 15 / 18 / 21 + G (8-view mean) + metadata block M (v19 encoding; metadata unchanged by the disc)
  v19  - v23 + the v8 lesion block L (pd + dl masked views; v8's own PAD / padloc features), alpha 0.5 as frozen
  probe + M - each paper probe's frozen feature (Open = view-0 G; DermLIP encode_image) + M
  (vF is added by final/vf.py with within-class LEACE on the disc flag)
BlockProbe arms: block weights as frozen; C chosen by accuracy on the training-environment validation set over {0.3, 1, 3, 10, 30}
(ties -> smaller C), fit on training rows.  Comparators: the three paper probes refitted on the disc data with their own code
(locprobes.py) and the three probe + M.  v8L reference: v8's saved E5 predictions (results/v8/location_scores.csv.gz).
Patient-level paired bootstrap (boot.FoldBoot, 10,000, seed 20261215).  Reported: reversed AUROC / accuracy / BACC, clean AUROC / acc."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v19"), str(REP / "v17"), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v13 as V, v19, boot
from probe import BlockProbe
L = Path("/workspace/data/final/loc"); RES = ROOT / "results/final"; RES.mkdir(parents=True, exist_ok=True)
CS = (0.3, 1.0, 3.0, 10.0, 30.0); USE = (15, 18, 21, "G"); LAYERS = (6, 9, 12, 15, 18, 21, "G")
PROBES = {"Open": "Open", "DermLIP_ViT": "DermLIP_ViT-B-16", "DermLIP_PanDerm": "DermLIP_PanDerm-B"}
SETS = ("train", "val", "test", "clean")


def _npz(f):
    z = np.load(f); z = {k: z[k] for k in z.files}; return {k: i for i, k in enumerate(z["keys"])}, z      # load once (npz members re-read on access)


def inputs(v):
    """For position v: d (E5 table), idx, y, and blk(name) -> {set: array} where disc rows use the disc render."""
    d = pd.read_csv(L / "table_e5.csv"); idx = {s: np.flatnonzero((d.split == s).to_numpy()) for s in ("train", "val", "test")}; idx["clean"] = idx["test"]
    nm = d.img_id.to_numpy(); pres = d.pres.to_numpy().astype(bool)
    rows = {s: (nm[idx[s]], pres[idx[s]] & (s != "clean")) for s in SETS}
    dfz = {k: _npz(L / f"feat_dfz_{k}.npz") for k in ("clean", v)}
    dl = {(p, k): _npz(L / f"feat_{f}_{k}.npz") for p, f in PROBES.items() if p != "Open" for k in ("clean", v)}
    Lc = (V.V11.L("pad", list(nm)), {n: i for i, n in enumerate(nm)}); dn = list(nm[pres]); Ld = (V.V11.L(f"padloc_{v}", dn), {n: i for i, n in enumerate(dn)})
    Mall = v19.metadata("PAD", list(nm)); mpos = {n: i for i, n in enumerate(nm)}
    cache = {}

    def take(src, s):
        names, disc = rows[s]; out = []
        for n, dd in zip(names, disc): out.append(src(v if dd else "clean", n))
        return np.stack(out).astype(np.float64)

    def blk(b):
        if b in cache: return cache[b]
        if b in USE:
            j = LAYERS.index(b); f = lambda k, n, j=j: dfz[k][1]["F"][dfz[k][0][n], :, j].astype(np.float32).mean(0)
        elif b == "OpenG":
            f = lambda k, n: dfz[k][1]["F"][dfz[k][0][n], 0, -1].astype(np.float32)
        elif b == "L":
            f = lambda k, n: (Ld if k != "clean" else Lc)[0][(Ld if k != "clean" else Lc)[1][n]]
        elif b == "M":
            f = lambda k, n: Mall[mpos[n]]
        else:
            f = lambda k, n, b=b: dl[(b, k)][1]["X"][dl[(b, k)][0][n]]
        cache[b] = {s: take(f, s) for s in SETS}; return cache[b]
    y = {s: d.mal.to_numpy()[idx[s]].astype(int) for s in SETS}; A = pres[idx["train"]].astype(int)
    return d, idx, y, blk, A


def fit_choose(B, w, y, transform=None):
    """B: list of {set: X}; choose C on val accuracy, fit on train; transform(list of {set: X}) -> same (e.g. LEACE), applied first."""
    if transform is not None: B = transform(B)
    best = None
    for C in CS:
        m = BlockProbe(list(w), C, maxiter=500); m.fit([b["train"] for b in B], y["train"])
        a = float((m.predict_proba([b["val"] for b in B]).argmax(1) == y["val"]).mean())
        if best is None or a > best[0]: best = (a, C, m)
    P = {s: best[2].predict_proba([b[s] for b in B]) for s in ("test", "clean")}
    return P, {"C": best[1], "val_acc": round(best[0], 4)}


def arms_base(blk, y):
    out, ch = {}, {}
    out["v23"], ch["v23"] = fit_choose([blk(b) for b in USE] + [blk("M")], [1, 1, 1, 1, 1], y)
    out["v19"], ch["v19"] = fit_choose([blk(b) for b in USE] + [blk("L"), blk("M")], [1, 1, 1, 1, 0.5, 1], y)
    for p in PROBES:
        out[f"{p}+M"], ch[f"{p}+M"] = fit_choose([blk("OpenG" if p == "Open" else p), blk("M")], [1, 1], y)
    return out, ch


def run(extra=None, methods=("v19", "v23", "v8L"), tag="step1b"):
    """extra(v, blk, y, A) -> ({arm: P}, {arm: choice}) adds arms (vF).  Writes results/final/{tag}*.csv."""
    v8 = pd.read_csv(ROOT / "results/v8/location_scores.csv.gz"); v8 = v8[(v8.test == "PAD_E5") & (v8.arm == "v8L")]
    rows, sc, chs = [], [], []
    for v in ("inside", "outside"):
        d, idx, y, blk, A = inputs(v); te = idx["test"]; nm = d.img_id.to_numpy()[te]; pt = d.patient_id.to_numpy()[te]
        P, ch = arms_base(blk, y)
        if extra is not None:
            p2, c2 = extra(v, blk, y, A); P.update(p2); ch.update(c2)
        e = v8[v8.position == v].set_index("image").loc[nm]; assert (e.label.to_numpy() == y["test"]).all()
        P["v8L"] = {"test": np.c_[1 - e.p_reversed, e.p_reversed], "clean": np.c_[1 - e.p_clean, e.p_clean]}
        for p, f in PROBES.items():
            r = {w: pd.read_csv(L / f"probe_{f}_{v}_{'reversed' if w == 'test' else 'clean'}.csv").set_index("image").loc[nm].p1.to_numpy() for w in ("test", "clean")}
            P[p] = {w: np.c_[1 - r[w], r[w]] for w in r}
        for a, c in ch.items(): chs.append({"position": v, "arm": a, **c})
        for a in P:
            sc.append(pd.DataFrame({"position": v, "arm": a, "image": nm, "patient_id": pt, "label": y["test"], "present": d.pres.to_numpy()[te],
                                    "p_reversed": P[a]["test"][:, 1], "p_clean": P[a]["clean"][:, 1]}))
        FB = boot.FoldBoot([(y["test"], pt)])
        for m_ in methods:
            for c in list(PROBES) + [f"{p}+M" for p in PROBES]:
                for w in ("test", "clean"):
                    r = FB.contrast([P[m_][w]], [P[c][w]], alpha=0.05)
                    for k, name in (("auroc", "auroc"), ("err", "accuracy"), ("bacc", "bacc")):
                        x = r[k]; s = -1 if k == "err" else 1
                        lo, hi = (x["lo95"], x["hi95"]) if s == 1 else (-x["hi95"], -x["lo95"])
                        rows.append({"position": v, "which": "reversed" if w == "test" else "clean", "method": m_, "comparator": c, "metric": name,
                                     "method_val": x["val_a"] if s == 1 else 1 - x["val_a"], "comparator_val": x["val_b"] if s == 1 else 1 - x["val_b"],
                                     "diff": s * x["diff"], "lo95": lo, "hi95": hi, "p": x["p"]})
        print(v, {a: round(boot.point(y["test"], P[a]["test"])["auroc"], 4) for a in P}, flush=True)
    R = pd.DataFrame(rows); R.to_csv(RES / f"{tag}.csv", index=False); pd.concat(sc).to_csv(RES / f"{tag}_scores.csv.gz", index=False)
    pd.DataFrame(chs).to_csv(RES / f"{tag}_choices.csv", index=False)
    print(R[(R.metric == "auroc")].round(4).to_string(), flush=True); return R


if __name__ == "__main__":
    run()
