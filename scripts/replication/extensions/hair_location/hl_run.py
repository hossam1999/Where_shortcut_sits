"""A79 steps 1, 3 and 4 (CPU, float64, 4 threads per process, CUDA hidden).
    python hl_run.py time                       one real-size fit per arm on random data
    python hl_run.py select main 0 inside       five arms of one design, fold and training position: training and validation rows only
    python hl_run.py select cbd 1 -             Part B: N0 and N1 of one ISIC 2018 split
    python hl_run.py freeze                     choices.json (commit and push it next)
    python hl_run.py score                      every test set once, behind a start marker, only if the pushed choices.json is identical
    python hl_run.py stats | verify | write | manifest      from the saved private predictions"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import hl as H; N, lc = H.N, H.lc; sys.path.insert(0, str(H.EXT / "cpt")); import n19_run as A77, n19_stats, cp_score as A75
assert Path(A77.__file__).resolve() == H.EXT / "natural19/n19_run.py" and Path(A75.__file__).resolve() == H.EXT / "cpt/cp_score.py"
CODE = ("hl.py", "hl_prep.py", "hl_run.py", "hl_report.py"); REUSED = tuple("scripts/replication/extensions/" + p for p in ("natural19/n19.py", "natural19/n19_run.py", "natural19/n19_prep.py", "cpt/cp_score.py", "loc_confirm/lc.py", "a7_a8_pad/stages.py", "a7_a8_pad/core.py")) + ("scripts/replication/final/pdfeat.py", "scripts/replication/arm_v3/armv3.py", "src/wtss/data/isic2019.py")
HEADS = H.PRIV / "heads"; PRED = H.PRIV / "scores/predictions.csv.gz"; PREDB = H.PRIV / "scores/predictions_cbd.csv.gz"; git, row, plain, peak = A77.git, A77.row, n19_stats.plain, A77.peak
TASKS = [(q, k, t) for q in H.DESIGNS for k in range(5) for t in H.POSITIONS]; TASKSB = [("cbd", k, "-") for k in range(1, 6)]; name = lambda q, k, t: f"{q}_{k}_{t}" if t != "-" else f"{q}_split{k}"; CBD = Path("/workspace/data/p16_cbdebug"); CBDF = Path("/workspace/data/final/pd/cbd224.npz")


def timing(n=2200, nv=700):
    m = lc.cpu_mods(); m.torch.set_num_threads(4); r = np.random.default_rng(0); y = (r.random(n + nv) < .18).astype(int); F = r.normal(size=(n + nv, 4, 1024)).astype(np.float16); F[:, :, :40] += (y[:, None, None] * .15).astype(np.float16); ids = np.array([f"r{i}" for i in range(n + nv)]); z = {v: (ids, F + r.normal(scale=.1, size=F.shape).astype(np.float16)) for v in ("clean", "masked") + H.POSITIONS}
    st = H.Store(z); a = np.where(y == 1, r.random(n + nv) < .9, r.random(n + nv) < .1).astype(int); e = pd.DataFrame({"image": ids, "y": y, "a": a}); tr, va = e[:n], e[n:]
    for arm in H.ARMS: t = time.time(); c, *_ = H.fit_arm(m, arm, tr, va, st, "t", set(ids)); print("TIMING", arm, n, c["C"], c["status"], f"whole grid {time.time() - t:.1f}s; peak {peak():.1f} GB", flush=True)


# ------------------------------------------------------------------ selection (training and validation rows only)
def cbd_raw(m, k):
    """Part B: T4's own training and validation originals of A75, clean PanDerm-L features, natural artifact labels of the training rows.  Test rows are dropped before any feature is read."""
    S = m.St.a8_raw_splits("cbd")[k - 1]; assert S["split"] == f"split{k}"; e = np.zeros(0, int); return {**S, "te": e, "pres_te": e.astype(bool)}


def select(q, k, t):
    k = int(k); t0 = time.time(); nm = name(q, k, t); HEADS.mkdir(parents=True, exist_ok=True); o = H.PRIV / f"select_{nm}.json"; assert not o.exists() and not (H.RES / "choices.json").exists(); m = lc.cpu_mods(); m.torch.set_num_threads(4); ch, grid, size = {}, {}, {}
    if q == "cbd": R0 = cbd_raw(m, k); arms = ("N0", "N1")
    else:
        E = trainval(q, k, t); tr, va = E["train"], E["val"]; ids = set(tr.image) | set(va.image); T = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); feas = set(T.image[T.feasible]) & ids; st = H.Store.load(("clean", "masked") + H.POSITIONS, ids); arms = H.ARMS
    for a in arms:
        if q == "cbd": c, g, best = N.select_n(m, R0, a); R = R0
        else: c, g, best, R = H.fit_arm(m, a, tr, va, st, nm, feas)
        grid[a] = g; y = R["y"]; size[a] = {"train": len(R["tr"]), "train_melanoma": int(y[R["tr"]].sum()), "val": len(R["va"]), "val_melanoma": int(y[R["va"]].sum()), "training_ids_sha256": lc.sha_text(np.asarray(R["ids"])[R["tr"]])}
        if best is not None:
            h, tf = best; f = HEADS / f"{nm}_{a}.npz"; np.savez(f, **N.pack(h, tf)); P = dict(np.load(f)); V = R["clean"](R["va"]); assert np.array_equal(N.predict(m, P, V), h.predict_proba(tf(V))[:, 1]), "the packed classifier differs from the fitted one"; c.update(erased_flags=list(map(int, h.used)), head_sha256=lc.sha_file(f))
        ch[a] = c; print("ARM", nm, a, {z: c.get(z) for z in ("lambda", "C", "val_auroc", "status", "n_failed_candidates", "erased_flags")}, f"{time.time() - t0:.0f}s; peak {peak():.1f} GB", flush=True)
    o.write_text(json.dumps(plain({"design": q, "fold": k, "position": t, "choices": ch, "grid": grid, "originals": size, "seconds": round(time.time() - t0)}), indent=1, default=str)); print("SELECT_DONE", nm, f"{time.time() - t0:.0f}s", flush=True)


def trainval(q, k, t):
    """The training and the validation set of one task; no test set is returned."""
    E = H.load_design(); return {s: E[(q, k, f"{s}_{t}")] for s in ("train", "val")}


def inputs(): return {**{str(p): lc.sha_file(p) for v in H.FEATS for p in H.FEATS[v]}, **{f: lc.sha_file(H.PRIV / f) for f in ("design.csv", "cohort.csv", "place.csv", "masks224.npy")}, "cbd224.npz": lc.sha_file(CBDF), "cbd T4 predictions (A75)": lc.sha_file(A75.T4P)}


def freeze():
    H.RES.mkdir(parents=True, exist_ok=True); o = H.RES / "choices.json"; assert not o.exists() and not (H.RES / "scored").exists(); here = [str((H.HERE / c).relative_to(H.ROOT)) for c in CODE]; assert not git("status", "--porcelain", "--", *here, *REUSED, str(H.DOC / "PROTOCOL.md")), "commit the code first"
    i = inputs(); pf = json.load(open(H.PRIV / "prep_feats.json")); assert all(i[p] == q["sha256"] for p, q in pf["files"].items()) and i["design.csv"] == pf["design_sha256"] and i["place.csv"] == pf["place_sha256"]; sel = {name(*t): json.load(open(H.PRIV / f"select_{name(*t)}.json")) for t in TASKS + TASKSB}; bad = [f"{s} {a}: {c['status']}" for s, q in sel.items() for a, c in q["choices"].items() if c["status"] != "ok"]; assert not bad, bad
    ch = {"study": "A79 HAIRLOC-20261223-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(H.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(H.ROOT / c) for c in [*here, *REUSED]}, "grids": {"C": [0.3, 1.0, 3.0, 10.0, 30.0], "lambda (T4)": [0.01, 0.1, 1.0]}, "inputs_sha256": i, "bootstrap": {"seed": H.SEED, "seed_part_B": A75.SEED, "draws": H.N_BOOT, "min_valid": H.MIN_VALID}, "sets": sel}
    o.write_text(json.dumps(plain(ch), indent=1, default=str)); print("FROZEN", ch["code_commit"], len(sel), "sets")


def score():
    rel = (H.RES / "choices.json").relative_to(H.ROOT); git("fetch", "-q", "origin", H.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (H.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"; ch = json.load(open(H.ROOT / rel))
    assert ch["protocol_sha256"] == lc.sha_file(H.DOC / "PROTOCOL.md") and all(lc.sha_file(H.ROOT / c) == h for c, h in ch["code_sha256"].items()) and ch["inputs_sha256"] == inputs() and not PRED.exists() and not PREDB.exists(), "code, protocol or inputs changed"
    m = lc.cpu_mods(); W = {}
    for s, q in ch["sets"].items():
        for a, c in q["choices"].items(): f = HEADS / f"{s}_{a}.npz"; assert lc.sha_file(f) == c["head_sha256"]; W[(s, a)] = dict(np.load(f))
    E = H.load_design(); st = H.Store.load(("clean", "masked"), {i for (q, k, s), e in E.items() if s in H.TEST_SETS for i in e.image}); z = np.load(CBDF); sb = N.Store({"clean": (z["keys"].astype(str), z["F"])}); B = {k: pd.read_csv(CBD / f"split{k}_test.csv") for k in range(1, 6)}; PRED.parent.mkdir(exist_ok=True); A77.start(H.RES / "scored" / "all_test_sets.started"); out, ob = [], []
    for q, k, t in TASKS:
        im = sorted({i for s in H.TEST_SETS for i in E[(q, k, s)].image}); X = {v: st.w(v, im) for v in ("clean", "masked")}
        for a in H.ARMS: p = N.predict(m, W[(name(q, k, t), a)], X["masked" if a[0] == "M" else "clean"]); assert np.isfinite(p).all(); out.append(pd.DataFrame({"design": q, "fold": k, "trained": t, "arm": a, "image": im, "p1": p}))
    for q, k, t in TASKSB:
        im = [Path(i).stem for i in B[k].image]; X = sb.w("clean", im)
        for a in ("N0", "N1"): p = N.predict(m, W[(name(q, k, t), a)], X); assert np.isfinite(p).all(); ob.append(pd.DataFrame({"split": k, "arm": a, "image": im, "label": B[k].label.astype(int), "p1": p}))
    for P, f in ((pd.concat(out), PRED), (pd.concat(ob), PREDB)): u = f.with_name("tmp_" + f.name); P.to_csv(u, index=False); os.replace(u, f); print("SCORED", f.name, len(P), "rows", lc.sha_file(f), flush=True)


# ------------------------------------------------------------------ analysis (saved predictions only)
W1 = ("The location effect also appeared with naturally occurring hair", "The location effect was not confirmed with naturally occurring hair", "With naturally occurring hair the interaction was reversed"); W2 = ("Erasure improved the masked classifier when hair lay inside the lesion", "Erasure did not improve the masked classifier when hair lay inside the lesion", "Erasure reduced the masked classifier when hair lay inside the lesion")
wording = lambda w, r: "No verdict (too few valid draws)" if r["n_valid"] < H.MIN_VALID else w[0] if r["lo975"] > 0 else w[2] if r["hi975"] < 0 else w[1]
overcorrects = lambda rev, corr: bool(rev - corr > 0.02 + 1e-12)          # 1e-12: float rounding at the limit


def loss(A, arm, t): return A(arm, t, "rev_outside") - A(arm, t, "rev_inside")                # trained with hair at t: what the arm loses when the test hair is inside instead of outside


def interaction(A, arm): return loss(A, arm, "inside") - loss(A, arm, "outside")


def h2(A): return A("M1", "inside", "rev_inside") - A("M0", "inside", "rev_inside")


def columns(P, E, q):
    """{(arm, trained, fold, test set): (images, y, p1)} of one design; the same images for every classifier."""
    G = {x: g.set_index("image").p1 for x, g in P[P.design == q].groupby(["arm", "trained", "fold"], sort=False)}; C = {}
    for (a, t, k), p in G.items():
        assert p.index.is_unique
        for s in H.TEST_SETS: e = E[(q, k, s)]; C[(a, t, k, s)] = (tuple(e.image), e.y.to_numpy(), p.loc[list(e.image)].to_numpy())
    return C


def analyse(P, E, unit, n=H.N_BOOT, seed=H.SEED, designs=H.DESIGNS):
    R, F = [], []
    for q in designs:
        C = columns(P, E, q); pt, D, _ = A77.Boot(unit, n, seed).run(C); arms = [a for a in H.ARMS if any(c[0] == a for c in C)]; me = lambda d: (lambda a, t, s: np.mean([d[(a, t, k, s)] for k in range(5)], 0)); ap, ad = me(pt), me(D); prim = q == "main"; base = {"design": q}
        r = row("primary" if prim else "other design", "H1: interaction I of M0", interaction(ap, "M0"), interaction(ad, "M0"), True, **base); r["result"] = wording(W1, r) if prim else ""; R.append(r); r = row("primary" if prim else "other design", "H2: M1 - M0, hair inside in training and test", h2(ap), h2(ad), True, **base); r["result"] = wording(W2, r) if prim else ""; R.append(r)
        x = ap("M1", "inside", "rev_inside"), ap("M1", "inside", "corr_inside"); R.append(row("over-correction", "M1, hair inside: reversed - correlated", x[0] - x[1], ad("M1", "inside", "rev_inside") - ad("M1", "inside", "corr_inside"), **base, result="over-corrected" if overcorrects(*x) else "not over-corrected"))
        for a in arms:
            if a != "M0": R.append(row("interaction", f"I of {a}", interaction(ap, a), interaction(ad, a), **base))
            R += [row("loss", f"loss of {a}, trained with hair {t}", loss(ap, a, t), loss(ad, a, t), **base) for t in H.POSITIONS] + [row("auroc", f"{a}, trained {t}, {s}", ap(a, t, s), ad(a, t, s), **base) for t in H.POSITIONS for s in H.TEST_SETS]
        o = lambda A, x, y, t: A(x, t, f"rev_{t}") - A(y, t, f"rev_{t}")
        for x, y in (("M0", "N0"), ("M1", "N1"), ("N1", "N0"), ("M1", "M0"), ("N1", "M0"), ("T4", "M0"), ("T4", "N1"), ("T4", "N0"), ("T4", "M1")): R += [row("contrast", f"{x} - {y}, hair {t}", o(ap, x, y, t), o(ad, x, y, t), **base) for t in H.POSITIONS]
        R.append(row("crossover", "(M0 - N0) with hair outside minus (M0 - N0) with hair inside", o(ap, "M0", "N0", "outside") - o(ap, "M0", "N0", "inside"), o(ad, "M0", "N0", "outside") - o(ad, "M0", "N0", "inside"), **base))
        for k in range(5):
            f = lambda d, k=k: (lambda a, t, s: d[(a, t, k, s)]); fp, fd = f(pt), f(D); F.append({**row("per fold", "I of M0", interaction(fp, "M0"), interaction(fd, "M0")), "design": q, "fold": k}); F.append({**row("per fold", "H2: M1 - M0, hair inside", h2(fp), h2(fd)), "design": q, "fold": k}); F += [{"label": "*", "kind": "auroc", "quantity": f"{a}, trained {t}, {s}", "estimate": float(pt[(a, t, k, s)]), "design": q, "fold": k} for a in arms for t in H.POSITIONS for s in H.TEST_SETS]
    return R, F


def part_b(P, T4, n=A75.N_BOOT, seed=A75.SEED):
    """A75's estimator: AUROC per split, mean over splits; one multinomial weight per unique image, shared across splits and methods."""
    from wtss.stats import _WeightedAUC; K = range(1, 6); ref = {k: P[(P.split == k) & (P.arm == "N0")].reset_index(drop=True) for k in K}; col = {}
    for k in K:
        for a, g in (("N0", P[(P.split == k) & (P.arm == "N0")]), ("N1", P[(P.split == k) & (P.arm == "N1")]), ("T4", T4[T4.split == k])): g = g.set_index("image").loc[ref[k].image]; assert len(g) == len(ref[k]) == (T4.split == k).sum() and (g.label.to_numpy() == ref[k].label.to_numpy()).all(); col[(a, k)] = g.p1.to_numpy(float)
    ids = np.concatenate([ref[k].image for k in K]); off = np.cumsum([0] + [len(ref[k]) for k in K]); f = {q: _WeightedAUC(ref[q[1]].label.to_numpy().astype(int), x) for q, x in col.items()}; D = {q: [] for q in col}
    for w in A75.bench().weights(ids, n, seed):
        for q, fn in f.items(): D[q].append(fn(w[:, off[q[1] - 1]:off[q[1]]]))
    D = {q: np.concatenate(v) for q, v in D.items()}; M = lambda a: np.mean([D[(a, k)] for k in K], 0); R = []; add = lambda kind, q, x, **kw: R.append(row(kind, q, x[0], x[1:], design="ISIC 2018 (Part B)", **kw))
    x = M("T4") - M("N1"); add("part B", "T4 - N1, mean of five splits", x); lo, hi = R[-1]["lo95"], R[-1]["hi95"]; R[-1]["result"] = "erasure alone matched the full model" if lo >= -0.02 and hi <= 0.02 else "estimate and interval only"; add("part B", "N1 - N0, mean of five splits", M("N1") - M("N0"))
    for a in ("N0", "N1", "T4"): add("part B auroc", f"{a}, mean of five splits", M(a)); [add("part B auroc", f"{a}, split {k}", D[(a, k)]) for k in K]
    return R


def compute():
    k = pd.read_csv(H.PRIV / "cohort.csv", dtype={"image": str, "group": str}); R, F = analyse(pd.read_csv(PRED, dtype={"image": str}), H.load_design(), dict(zip(k.image, k.group))); return plain({"rows": R + part_b(pd.read_csv(PREDB, dtype={"image": str}), pd.read_csv(A75.T4P, dtype={"image": str})), "per_fold": F})


def stats(): o = H.PRIV / "stats.json"; assert not o.exists(); o.write_text(json.dumps(compute(), indent=1)); print("STATS_DONE")


def verify(): a = json.dumps(json.loads(json.dumps(compute())), sort_keys=True); assert a == json.dumps(json.load(open(H.PRIV / "stats.json")), sort_keys=True), "differs"; print("IDENTICAL statistics recomputed from the saved predictions")


if __name__ == "__main__":
    s = sys.argv[1]
    if s in ("write", "manifest"): import hl_report; getattr(hl_report, s)()
    else: {"time": timing, "select": select, "freeze": freeze, "score": score, "stats": stats, "verify": verify}[s](*sys.argv[2:])
