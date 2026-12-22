"""A77 steps 1, 3 and 4 (CPU, float64, 4 threads per process, CUDA hidden).
    python n19_run.py time               one T4 fit and one erasure at real size on random data, with peak memory
    python n19_run.py select 1 3         all six arms of one bias and split: training and validation rows only; the chosen classifiers are packed and saved privately
    python n19_run.py freeze             choices.json (commit and push it next)
    python n19_run.py score              every test set once, behind a start marker, only if the pushed choices.json is identical
    python n19_run.py stats | verify | write | manifest     from the saved private predictions"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, resource, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import n19 as N; lc = N.lc
CODE = ("n19.py", "n19_prep.py", "n19_run.py", "n19_report.py"); REUSED = ("scripts/replication/extensions/loc_confirm/lc.py", "scripts/replication/extensions/a7_a8_pad/stages.py", "scripts/replication/extensions/a7_a8_pad/core.py", "scripts/replication/final/pdfeat.py", "scripts/replication/final/vf.py")
PRED = N.PRIV / "scores/predictions.csv.gz"; HEADS = N.PRIV / "heads"; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def git(*a): return subprocess.run(["git", *a], cwd=N.ROOT, capture_output=True, check=True).stdout


def timing(n=12000, nv=2000):
    m = lc.cpu_mods(); m.torch.set_num_threads(4); r = np.random.default_rng(0); y = (r.random(n + nv) < .18).astype(int); F = r.normal(size=(n + nv, 4, 1024)).astype(np.float16); F[:, :, :40] += (y[:, None, None] * .15).astype(np.float16); G = {v: (F + r.normal(scale=.1, size=F.shape).astype(np.float16)) for v in lc.POS}; ids = np.array([f"r{i}" for i in range(n + nv)]); pres = r.random(n + nv) < .5; e = np.zeros(0, int)
    w = lambda A, q: [A[np.asarray(q, int)].astype(np.float64)[:, j] for j in range(4)]; R = dict(split="random", tr=np.arange(n), va=np.arange(n, n + nv), te=e, y=y, ids=ids, groups=ids, nat=(r.random((n + nv, 8)) < .3).astype(int), clean=lambda q: w(F, q), disc=lambda q, v: w(G[v], q), pres_tr=pres[:n], pres_va=pres[n:], pres_te=e.astype(bool))
    t = time.time(); S = m.St.a8_sets("n19", raw=[R])[0]; print("sets", round(time.time() - t, 1), "s", flush=True)
    for a, C, l in (("T4", 1.0, .1), ("T4", 30.0, .01), ("T3", 3.0, .1)): t = time.time(); h, tf, _ = m.St.fit8(a, S, C, l); print("TIMING", a, C, l, "iterations", h.n_iter, round(time.time() - t, 1), "s; peak GB", round(peak(), 1), flush=True)


def select(b, k):
    k = int(k); t0 = time.time(); nm = N.name(b, k); HEADS.mkdir(exist_ok=True); o = N.PRIV / f"select_{nm}.json"; assert not o.exists() and not (N.RES / "choices.json").exists(); m = lc.cpu_mods(); m.torch.set_num_threads(4)
    D = N.split_set(b, k); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); R = N.raw_split(D, N.Store.load(), set(T.image[T.feasible]), nm); S = m.St.a8_sets("n19", raw=[R])[0]; assert all(len(t[1]) == 0 for t in S["test"].values()) and not set(R["ids"]) & set(D["test"].image); ch, grid = {}, {}; Vc = R["clean"](R["va"])
    for a in N.ARMS:
        c, g, best = N.select_n(m, R, a) if a[0] == "N" else N.select_t(m, S, a); grid[a] = g
        if best is not None:
            h, tf = best; P = N.pack(h, tf); f = HEADS / f"{nm}_{a}.npz"; np.savez(f, **P); P = dict(np.load(f)); assert np.array_equal(N.predict(m, P, Vc), h.predict_proba(tf(Vc))[:, 1]), "the packed classifier differs from the fitted one"
            c.update(erased_flags=list(map(int, h.used)), head_sha256=lc.sha_file(f))
        ch[a] = c; print("ARM", nm, a, {q: c.get(q) for q in ("lambda", "C", "val_auroc", "status", "n_failed_candidates", "erased_flags")}, f"{time.time() - t0:.0f}s; peak {peak():.1f} GB", flush=True)
    y = R["y"]; o.write_text(json.dumps({"bias": b, "split": k, "choices": ch, "grid": grid, "originals": {"train": len(R["tr"]), "train_melanoma": int(y[R["tr"]].sum()), "val": len(R["va"]), "val_melanoma": int(y[R["va"]].sum()), "train_disc_present": int(R["pres_tr"].sum())}, "training_ids_sha256": lc.sha_text(R["ids"][R["tr"]]), "seconds": round(time.time() - t0)}, indent=1, default=str)); print("SELECT_DONE", nm, f"{time.time() - t0:.0f}s", flush=True)


def input_hashes(): return {**{f"pd/n19_{v}.npz": lc.sha_file(N.PRIV / f"pd/n19_{v}.npz") for v in ("clean",) + lc.POS}, "table.csv": lc.sha_file(N.PRIV / "table.csv"), "epvt_scores": lc.sha_file(N.EPVT / "arms/scores_test_bias1_0.9.csv.gz")}


def freeze():
    N.RES.mkdir(parents=True, exist_ok=True); o = N.RES / "choices.json"; assert not o.exists() and not (N.RES / "scored").exists(); here = [str((N.HERE / c).relative_to(N.ROOT)) for c in CODE]; assert not git("status", "--porcelain", "--", *here, *REUSED, str(N.DOC / "PROTOCOL.md")), "commit the code first"
    pf = json.load(open(N.PRIV / "prep_feats.json")); h = input_hashes(); assert all(h[f"pd/n19_{v}.npz"] == s for v, s in pf["sha256"].items()); sel = {N.name(b, k): json.load(open(N.PRIV / f"select_{N.name(b, k)}.json")) for b, k in N.SETS}
    ch = {"study": "A77 NAT19-20261222-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(N.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(N.ROOT / c) for c in [*here, *REUSED]}, "trap_sets_commit": N.TRAPS_COMMIT, "artifact_labels": N.ARTS, "artifact_threshold": N.THR,
          "grids": {"C": [0.3, 1.0, 3.0, 10.0, 30.0], "lambda (T3, T4)": [0.01, 0.1, 1.0]}, "inputs_sha256": h, "clean_inputs_sha256": pf["clean_inputs_sha256"], "bootstrap": {"seed": N.SEED, "draws": N.N_BOOT, "min_valid": N.MIN_VALID}, "sets": sel}
    o.write_text(json.dumps(ch, indent=1, default=str)); print("FROZEN", ch["code_commit"])


def start(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as f: f.write(time.strftime("%F %T UTC", time.gmtime()) + "\n")


def score():
    rel = (N.RES / "choices.json").relative_to(N.ROOT); git("fetch", "-q", "origin", N.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (N.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; ch = json.load(open(N.ROOT / rel))
    assert ch["protocol_sha256"] == lc.sha_file(N.DOC / "PROTOCOL.md") and all(lc.sha_file(N.ROOT / c) == h for c, h in ch["code_sha256"].items()) and ch["inputs_sha256"] == input_hashes() and not PRED.exists(), "code, protocol or inputs changed"
    m = lc.cpu_mods(); H = {}
    for s, q in ch["sets"].items():
        for a, c in q["choices"].items():
            if c["status"] == "ok": f = HEADS / f"{s}_{a}.npz"; assert lc.sha_file(f) == c["head_sha256"]; H[(s, a)] = dict(np.load(f))
    st = N.Store.load(("clean",)); PRED.parent.mkdir(exist_ok=True); start(N.RES / "scored" / "all_test_sets.started"); out = []
    def add(b, k, test, d, arms):
        X = st.w("clean", d.image)
        for a in arms:
            if (N.name(b, k), a) in H: p = N.predict(m, H[(N.name(b, k), a)], X); assert np.isfinite(p).all(); out.append(pd.DataFrame({"bias": b, "split": k, "test": test, "arm": a, "image": d.image.to_numpy(), "label": d.label.to_numpy(), "p1": p}))
    for b, k in N.SETS: add(b, k, "own", N.split_table("test", b, k), N.ARMS)
    for b in ("1", "0.9"): z = N.split_table("test", "0", 1); D = N.split_set(b, 1); add(b, 1, "unbiased", z[~z.image.isin(set(D["train"].image) | set(D["val"].image))].reset_index(drop=True), ("T4", "T3", "N0"))
    P = pd.concat(out); t = PRED.with_name("tmp_" + PRED.name); P.to_csv(t, index=False); os.replace(t, PRED); print("SCORED", len(P), "rows", lc.sha_file(PRED), flush=True)


# ------------------------------------------------------------------ analysis (saved predictions only)
class Boot:
    """Poisson(1) weight per unit (lesion group or image), one per draw, shared by every column (wtss.stats_crossed, P6's estimator); seeds resampled with replacement where a column set has seeds."""
    def __init__(self, unit, n=N.N_BOOT, seed=N.SEED, chunk=250): self.unit, self.n, self.seed, self.chunk = unit, n, seed, chunk
    def run(self, cols, n_seeds=0):
        """cols {key: (images, y, score)} -> (point {key: AUROC}, draws {key: array}, seed counts (n, n_seeds) or None)"""
        sys.path.insert(0, str(N.ROOT / "src")); from wtss.stats import _WeightedAUC; from sklearn.metrics import roc_auc_score
        pt, F = {}, {}; ids = sorted({str(self.unit[i]) for im, _, _ in cols.values() for i in im}); pos = {u: j for j, u in enumerate(ids)}; memo = {}
        for q, (im, y, s) in cols.items():
            y = np.asarray(y).astype(int); s = np.asarray(s, float); one = len(np.unique(y)) < 2; pt[q] = np.nan if one else float(roc_auc_score(y, s)); im = tuple(im); memo.setdefault(im, np.array([pos[str(self.unit[i])] for i in im])); F[q] = None if one else (memo[im], _WeightedAUC(y, s))
        g = np.random.default_rng(self.seed); D = {q: [] for q in cols}; cw = []
        for b0 in range(0, self.n, self.chunk):
            B = min(self.chunk, self.n - b0); W = g.poisson(1.0, size=(B, len(ids))).astype(np.float64)
            cw.append(g.multinomial(n_seeds or 1, np.full(n_seeds or 1, 1 / (n_seeds or 1)), size=B).astype(float))
            for q, f in F.items(): D[q].append(np.full(B, np.nan) if f is None else f[1](W[:, f[0]]))
        return pt, {q: np.concatenate(v) for q, v in D.items()}, np.concatenate(cw) if n_seeds else None


def interval(d, level): return lc.interval(d, level)


def row(kind, q, est, d, primary=False, **kw):
    r = {"label": "*", "kind": kind, "quantity": q, "estimate": float(est)}
    if d is not None:
        r["lo95"], r["hi95"], r["n_valid"] = interval(d, 95)
        if primary: r["lo975"], r["hi975"], _ = interval(d, 97.5)
    return {**r, **kw}


W1 = ("T4 exceeded our reproduction of EPVT", "T4 and our reproduction of EPVT were not separated", "Our reproduction of EPVT exceeded T4")
W2 = ("Erasure improved discrimination under natural artifact reversal in a second benchmark", "The benefit of erasure was not confirmed in the second benchmark", "Erasure reduced discrimination in the second benchmark")


def wording(w, r): return "No verdict (too few valid draws)" if r["n_valid"] < N.MIN_VALID else w[0] if r["lo975"] > 0 else w[2] if r["hi975"] < 0 else w[1]


def published_wording(t4): return "Above the published value" if t4 >= N.PUBLISHED + N.READ_ERR - 1e-12 else "Not above the published value within its reading error" if t4 > N.PUBLISHED else "Not above the published value"


def q1(unit, t, E, n=N.N_BOOT, seed=N.SEED):
    """T4 against EPVT's five seeds on one test set: mean over seeds of the paired difference; seeds crossed with units."""
    im = list(t.image); y = t.label.to_numpy(); s = sorted(E.seed.unique()); cols = {"T4": (im, y, t.p1)}
    for q in s: e = E[E.seed == q].set_index("image").loc[im]; assert (e.label.to_numpy().astype(int) == y).all(); cols[q] = (im, y, e.score)
    pt, D, cw = Boot(unit, n, seed).run(cols, len(s)); ep = np.stack([D[q] for q in s], 1); return pt["T4"], float(np.mean([pt[q] for q in s])), D["T4"] - (cw * ep).sum(1) / cw.sum(1), D["T4"], (cw * ep).sum(1) / cw.sum(1), {q: pt[q] for q in s}


def subset_rows(P, unit, keep, kind, tag, arms=("T4", "T3"), n=N.N_BOOT):
    """Bias 1, splits 1-5 on a subset of each test set: AUROC per arm (mean of splits) and the difference of the first two."""
    cols = {}; size = []
    for k in range(1, 6):
        for a in arms: g = P[(P.bias == "1") & (P.split == k) & (P.test == "own") & (P.arm == a)]; g = g[keep(k, g)]; cols[(a, k)] = (tuple(g.image), g.label.to_numpy(), g.p1.to_numpy())
        size.append((len(g), int(g.label.sum())))
    x = {"images_per_split": "/".join(str(a) for a, _ in size), "melanoma_per_split": "/".join(str(b) for _, b in size)}; pt, D, _ = Boot(unit, n).run(cols); m = lambda d, a: np.mean([d[(a, k)] for k in range(1, 6)], 0)
    if any(np.isnan(v) for v in pt.values()): return [{"label": "*", "kind": kind, "quantity": f"{a}, {tag}", "estimate": np.nan, **x, "result": "undefined: a split has one class only"} for a in arms]
    return [row(kind, f"{a}, {tag}", m(pt, a), m(D, a), **x) for a in arms] + [row(kind, f"{arms[0]} - {arms[1]}, {tag}", m(pt, arms[0]) - m(pt, arms[1]), m(D, arms[0]) - m(D, arms[1]), **x)]


PAIRS = (("T4", "T3"), ("T2", "T1"), ("N1", "N0"), ("T4", "N0"), ("T4", "N1"))


def analyse(P, E, les, n=N.N_BOOT, subsets=None):
    """P: predictions (bias, split, test, arm, image, label, p1); E {bias: EPVT scores on its own test set}; les {image: lesion ID}."""
    im = sorted(set(P.image)); unit = dict(zip(im, N.groups_of(im, les))); single = {i: i for i in im}; own = P[P.test == "own"]; g = {(b, k, a): d for (b, k, a), d in own.groupby(["bias", "split", "arm"], sort=False)}; arms = [a for a in N.ARMS if all((b, k, a) in g for b, k in N.SETS)]; R = []; per = []; c = lambda q: (tuple(g[q].image), g[q].label.to_numpy(), g[q].p1.to_numpy())
    for un, tag in ((unit, "lesion groups"), (single, "images")):                      # Q1 and Q2 first, each with both units
        a, e, d, dt, de, seeds = q1(un, g[("1", 1, "T4")], E["1"], n); p = tag == "lesion groups"; R.append(row("primary" if p else "image-level version", "Q1: T4 - EPVT, bias 1, split 1", a - e, d, True, unit=tag)); R[-1]["result"] = wording(W1, R[-1])
        if p: R += [row("published", "T4 beside the published EPVT value, bias 1, split 1", a, dt, published=N.PUBLISHED, result=published_wording(a)), row("auroc", "EPVT (five saved seeds), bias 1, split 1", e, de)]; per += [{"label": "*", "bias": "1", "split": 1, "arm": "EPVT", "seed": s, "auroc": v} for s, v in seeds.items()]
        pt, D, _ = Boot(un, n).run({(k, x): c(("1", k, x)) for k in range(1, 6) for x in arms}); M = lambda d, x: np.mean([d[(k, x)] for k in range(1, 6)], 0)
        R.append(row("primary" if p else "image-level version", "Q2: T4 - T3, bias 1, mean of splits 1-5", M(pt, "T4") - M(pt, "T3"), M(D, "T4") - M(D, "T3"), True, unit=tag)); R[-1]["result"] = wording(W2, R[-1])
        if p:
            R += [row("split", f"T4 - T3, bias 1, split {k}", pt[(k, "T4")] - pt[(k, "T3")], D[(k, "T4")] - D[(k, "T3")]) for k in range(1, 6)] + [row("auroc", f"{x}, bias 1, mean of splits 1-5", M(pt, x), M(D, x)) for x in arms] + [row("auroc", f"{x}, bias 1, split {k}", pt[(k, x)], D[(k, x)]) for k in range(1, 6) for x in arms]
            R += [row("contrast", f"{x} - {z}, bias 1, mean of splits 1-5", M(pt, x) - M(pt, z), M(D, x) - M(D, z)) for x, z in PAIRS[1:]] + [row("contrast", f"{x} - {z}, bias 1, split {k}", pt[(k, x)] - pt[(k, z)], D[(k, x)] - D[(k, z)]) for x, z in PAIRS[1:] for k in range(1, 6)]
    a, e, d, dt, de, seeds = q1(unit, g[("0.9", 1, "T4")], E["0.9"], n); R += [row("contrast", "T4 - EPVT, bias 0.9, split 1", a - e, d), row("auroc", "EPVT (five saved seeds), bias 0.9, split 1", e, de)]; per += [{"label": "*", "bias": "0.9", "split": 1, "arm": "EPVT", "seed": s, "auroc": v} for s, v in seeds.items()]
    pt, D, _ = Boot(unit, n).run({x: c(("0.9", 1, x)) for x in arms}); R += [row("auroc", f"{x}, bias 0.9, split 1", pt[x], D[x]) for x in arms] + [row("contrast", f"{x} - {z}, bias 0.9, split 1", pt[x] - pt[z], D[x] - D[z]) for x, z in PAIRS]
    for (b, k, x), d in g.items(): h = d.p1.to_numpy() > .5; y = d.label.to_numpy(); se, sp = float(h[y == 1].mean()), float((~h[y == 0]).mean()); per.append({"label": "*", "bias": b, "split": k, "arm": x, "images": len(d), "melanoma": int(y.sum()), "auroc": __import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y, d.p1), "balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp})
    if subsets:
        for kind, tag, keep in subsets: R += subset_rows(P, unit, keep, kind, tag, n=n)
        for b in ("1", "0.9"):
            u = P[(P.bias == b) & (P.test == "unbiased")]; q = {x: d for x, d in u.groupby("arm", sort=False)}; t = q["T4"]; tag = f"test_bias_0_1, trained at bias {b}"; x0 = {"images_per_split": str(len(t)), "melanoma_per_split": str(int(t.label.sum()))}
            pt, D, _ = Boot(unit, n).run({x: (tuple(d.image), d.label.to_numpy(), d.p1.to_numpy()) for x, d in q.items()}); R += [row("unbiased check", f"{x}, {tag}", pt[x], D[x], **x0) for x in q]; a, e, d, _, de, _ = q1(unit, t, unbiased_epvt(b, set(t.image)), n); R += [row("unbiased check", f"EPVT, {tag}", e, de, **x0), row("unbiased check", f"T4 - EPVT, {tag}", a - e, d, **x0)]
    return {"rows": R, "per_split": per, "lesion_groups": len(set(unit.values())), "images": len(im), "arms_scored": arms}


def unbiased_epvt(b, keep):
    out = []
    for s in range(5): e = pd.read_csv(N.EPVT / f"runs/epvt_a36_bias{b}_1_seed{s}/epvt__test_bias_0_1.csv.gz"); e["image"] = N.plain(e.image).to_numpy(); e = e[e.image.isin(keep)]; assert len(e) == len(keep); out.append(pd.DataFrame({"seed": s, "image": e.image, "label": e.label, "score": e.logit1 - e.logit0}))
    return pd.concat(out)


def registered_subsets(les):
    t12 = {l.strip() for l in open("/workspace/data/raw/isic2018/task12_ids.txt") if l.strip()}; assert len(t12) == 2594; tl = {k: {les.get(i) for i in N.split_table("train", "1", k).image if not pd.isna(les.get(i, np.nan))} for k in range(1, 6)}; G = {k: N.test_groups("1", k) for k in range(1, 6)}
    S = [("subset", "test images outside the ISIC 2018 Task 1/2 images", lambda k, g: ~g.image.isin(t12)), ("subset", "test images whose lesion is not in training", lambda k, g: np.array([pd.isna(les.get(i, np.nan)) or les[i] not in tl[k] for i in g.image]))]
    S += [("artifact group", f"test images with {a}", lambda k, g, a=a: G[k].loc[g.image, a].to_numpy()) for a in N.ARTS] + [("artifact group", "test images without any of the eight artifacts", lambda k, g: ~G[k].loc[g.image].to_numpy().any(1))]; return S


def compute():
    les = N.lesions(); P = pd.read_csv(PRED, dtype={"image": str, "bias": str}); e = N.epvt_scores(); E = {b: e[e.bias == float(b)] for b in ("1", "0.9")}; return analyse(P, E, les, subsets=registered_subsets(les))


def stats(): o = N.PRIV / "stats.json"; assert not o.exists(); o.write_text(json.dumps(compute(), indent=1)); print("STATS_DONE")


def verify(): a = json.dumps(json.loads(json.dumps(compute())), sort_keys=True); assert a == json.dumps(json.load(open(N.PRIV / "stats.json")), sort_keys=True), "differs"; print("IDENTICAL statistics recomputed from the saved predictions")


if __name__ == "__main__":
    s = sys.argv[1]
    if s in ("write", "manifest"): import n19_report; getattr(n19_report, s)()
    else: {"time": timing, "select": select, "freeze": freeze, "score": score, "stats": stats, "verify": verify}[s](*sys.argv[2:])
