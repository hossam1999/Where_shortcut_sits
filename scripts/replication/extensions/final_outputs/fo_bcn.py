"""A80 Part 2: the nine-class models on BCN20000, refitted at their frozen settings.   python fo_bcn.py fit R0|WZ|T4-9-Z released|rs0..rs4 | evaluate | export | recompute
R0: PanDerm's own linear probe on the one-view feature (v7l_p1/common.probe).  WZ: six blocks, clean training originals only, weight 1, bench.objective without the pair term.  T4-9-Z: originals plus both disc copies of every feasible training image, LEACE, bench.prepare / bench.fit (the code of its study).  Nothing is selected; C, lambda and pow come from the committed files.
Acceptance per model: weighted F1 within 0.02 of the committed value in every split and within 0.01 for the mean of the five lesion-disjoint splits."""
import os, sys
if sys.argv[1:2] not in (["evaluate"], ["recompute"]): os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import importlib.util, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
SPLITS = ("released", "rs0", "rs1", "rs2", "rs3", "rs4"); RS = SPLITS[1:]; MODELS = ("R0", "WZ", "T4-9-Z"); WORK = DATA / "final_outputs/bcn"; OUT = RES / "nine_class"; K = 9; B = 10_000; SEED = 20261227; MIN_VALID = 9_900
SEAL = ROOT / "results/extensions/multiclass_final/t4z/seal.json"; P1 = ROOT / "results/extensions/overnight_20261221/p1_results.json"; P4 = P1.with_name("p4_results.json"); COMPARE = (("T4-9-Z", "R0"), ("WZ", "R0"), ("T4-9-Z", "WZ"))


def by_path(name, p): s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


def tools():
    sys.path[:0] = [str(EXT.parent / "v7l_p1"), str(EXT / "a7_a8_pad"), str(ROOT / "src")]; import common, core; assert Path(common.__file__).parent.name == "v7l_p1" and Path(core.__file__).parent.name == "a7_a8_pad"; kit = ROOT / "scripts/extensions/multiclass_final/t4_kit"; sys.path.append(str(kit)); return common, core, by_path("bench", kit / "bench.py"), by_path("adapters", kit / "adapters.py")


class Blocks:
    """Six blocks of an image set: PanDerm-L W (4 x 1024) and the lesion crop's class token and mean token (2 x 1024)."""
    def __init__(self, versions, d):
        self.F = {}; feas = pd.read_csv(DATA / "v7l_p1/disc_table.csv"); assert (feas.image == d.image).all(); self.feasible = feas.feasible.to_numpy(bool)
        for v in versions: s = "bcn" if v == "clean" else f"bcnloc_{v}"; z = np.load(DATA / f"final/pd/{s}.npz", allow_pickle=True); k = z["keys"].astype(str); assert (k == (d.image if v == "clean" else d.image[self.feasible]).astype(str)).all(); Z = np.load(DATA / f"v7l_p1/zoom_{s}.npy", mmap_mode="r"); assert len(Z) == len(k) and Z.shape[1] == 2048; self.F[v] = (z["F"], Z)
        self.row = np.cumsum(self.feasible) - 1
    def get(self, v, i):
        i = np.asarray(i); assert v == "clean" or self.feasible[i].all(); r = i if v == "clean" else self.row[i]; W, Z = self.F[v]; w, z = W[r].astype(np.float64), np.asarray(Z[r], np.float64); return [w[:, j] for j in range(4)] + [z[:, :1024], z[:, 1024:]]


def fit_wz(bench, core, B_, y, C):
    """The recipe of protocol P1: PairHead statistics, objective with lambda 0, L-BFGS-B 500 + 2000."""
    from scipy.optimize import minimize
    h = core.PairHead(1.0); h.fit_stats(B_); x = h.features(B_); a = (x, y, np.ones(len(y)), np.zeros((0, 3), int), len(y), K, C, 0.0); s = lambda x0, n: minimize(bench.objective, x0, args=a, jac=True, method="L-BFGS-B", options=dict(maxiter=n, ftol=1e-10)); r = s(np.zeros((x.shape[1] + 1) * K), 500); n = int(r.nit)
    if not r.success and "ITERATIONS" in str(r.message).upper(): r = s(r.x, 2000); n += int(r.nit)
    assert r.success and np.isfinite(r.x).all(), r.message; M = r.x.reshape(-1, K); return lambda B2: bench.predict(h.features(B2), M), n


def fit_t4z(bench, core, ad, common, d, tr, X, C, lam):
    good = X.feasible[tr]; y = d.label.to_numpy()[tr].astype(int); orig, w, pairs = bench.prepare(y, good); fl, _ = common.flags(d.iloc[tr]); A = np.column_stack((np.arange(len(orig)) >= len(tr), fl[orig])).astype(int); used = common.eligible(A, y[orig]); assert 0 in used
    b = [np.concatenate(t) for t in zip(X.get("clean", tr), X.get("inside", tr[good]), X.get("outside", tr[good]))]; st = ad.leace_state(np.concatenate(b, 1), y[orig], A[:, used]); cut = np.cumsum([0] + [q.shape[1] for q in b]); h = core.PairHead(1.0)
    def erase(q): z = np.concatenate(q, 1); z = z - ((z - st["mu"]) @ st["L"]) @ st["R"]; return [z[:, i:j] for i, j in zip(cut, cut[1:])]
    b = erase(b); h.fit_stats(b); x = h.features(b); del b; w = w * (len(tr) / w.sum()); M, n = bench.fit(x, y[orig], w, pairs, len(tr), K, C, lam); return lambda B2: bench.predict(h.features(erase(B2)), M), n, [int(u) for u in used], len(pairs)


def fit(model, split):
    t0 = time.time(); WORK.mkdir(parents=True, exist_ok=True); o = WORK / f"{model}_{split}.npz"; assert not o.exists(), "already fitted; nothing is fitted twice"; common, core, bench, ad = tools(); import torch; torch.set_num_threads(4); d = common.load_df(); ix = common.split_idx(d, common.fold_ids(d), split); tr, te = ix["train"], ix["test"]; assert not set(tr) & set(te); y = d.label.to_numpy().astype(int); R = {}; info = {"model": model, "split": split, "train": len(tr), "test": len(te)}
    if split != "released": assert not set(d.lesion_id.iloc[tr]) & set(d.lesion_id.iloc[te])
    if model == "R0": sys.path.append("/workspace/envs/pdl_extra"); X = np.load(DATA / "v7l_p1/lp.npy"); assert len(X) == len(d); R["clean"] = common.probe(X[tr], y[tr], {"te": X[te]})["te"]
    else:
        X = Blocks(("clean",) if model == "WZ" and split == "released" else ("clean", "inside", "outside"), d)
        if model == "WZ": c = json.load(open(P1))["choices"][f"WZ|{split}"]; f, n = fit_wz(bench, core, X.get("clean", tr), y[tr], c["C"]); info.update(C=c["C"], n_iter=n, committed_n_iter=c["n_iter"])
        else: c = json.load(open(SEAL))[split]; assert c["pow"] == 0; f, n, used, pairs = fit_t4z(bench, core, ad, common, d, tr, X, c["C"], c["lambda"]); info.update(C=c["C"], lam=c["lambda"], n_iter=n, erased=used, triplets=pairs)
        R["clean"] = f(X.get("clean", te))
        if split != "released":
            from wtss.synthetic import presence_vector
            q = te[X.feasible[te]]; m = np.asarray(presence_vector(d.image.iloc[q].tolist(), d.binary_label.iloc[q].astype(int).tolist(), 0, "test_rev"), bool); base = R["clean"][X.feasible[te]]; R["disc_rows"] = q; R["marked"] = m
            for v in ("inside", "outside"): p = base.copy(); p[m] = f(X.get(v, q[m])); R[v] = p
    for k in ("clean", "inside", "outside"): assert k not in R or (np.isfinite(R[k]).all() and np.allclose(R[k].sum(1), 1, atol=1e-5))
    np.savez(o, rows=te, y=y[te], lesion=d.lesion_id.iloc[te].astype(str).to_numpy().astype(str), info=json.dumps(info), **R); print("FIT_DONE", json.dumps(info), f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ measures: everything follows from the (weighted) confusion counts
def from_counts(c):
    """c (..., K, K): true class by predicted class.  F1 of a class that neither occurs nor is predicted counts as 0 in the macro mean (rule of the earlier runs); recall / precision without a denominator is NaN."""
    c = np.asarray(c, float); tp = np.einsum("...ii->...i", c); s, p, n = c.sum(-1), c.sum(-2), c.sum((-2, -1)); dv = lambda a, b, z: np.divide(a, b, out=np.full(a.shape, z), where=b > 0); f1 = dv(2 * tp, s + p, 0.0); rec, pre = dv(tp, s, np.nan), dv(tp, p, np.nan)
    o = {"accuracy": tp.sum(-1) / n, "balanced_accuracy": np.nansum(rec, -1) / (s > 0).sum(-1), "weighted_f1": (f1 * s).sum(-1) / n, "macro_f1": f1.mean(-1)}; o.update({f"recall_{k}": rec[..., k] for k in range(K)}); o.update({f"precision_{k}": pre[..., k] for k in range(K)}); return o


def counts(y, pred, W): return (W @ np.eye(K * K)[np.asarray(y) * K + np.asarray(pred)]).reshape(len(W), K, K)


def nmean(L):
    A = np.stack(L); ok = np.isfinite(A); return np.divide(np.where(ok, A, 0).sum(0), ok.sum(0), out=np.full(A.shape[1:], np.nan), where=ok.sum(0) > 0)


def bootstrap(D, arms, crossed, seed=SEED, n=B):
    """t4z._block: draw the re-splits with replacement, then lesions within each drawn split; the same draws for every arm.  D: list of {y, lesion, arm: predicted class}."""
    sys.path.insert(0, str(EXT.parent / "v7l_p1")); from boot import lesion_weights
    rng = np.random.default_rng(seed); s = len(D); pt = {a: {m: float(v[0]) for m, v in {k: nmean([from_counts(counts(z["y"], z[a], np.ones((1, len(z["y"])))))[k] for z in D]) for k in from_counts(np.ones((K, K)))}.items()} for a in arms}
    pick = rng.integers(0, s, (n, s)) if crossed else np.zeros((n, 1), int); T = {a: {m: [np.full(n, np.nan) for _ in range(pick.shape[1])] for m in pt[a]} for a in arms}
    for j in range(pick.shape[1]):
        for k in range(s):
            r = np.flatnonzero(pick[:, j] == k)
            if not len(r): continue
            W = lesion_weights(D[k]["lesion"], len(r), rng).cpu().numpy()
            for a in arms:
                for m, v in from_counts(counts(D[k]["y"], D[k][a], W)).items(): T[a][m][j][r] = v
    return pt, {a: {m: nmean(v) for m, v in q.items()} for a, q in T.items()}


def row(e, d, **k): ok = d[np.isfinite(d)]; g = len(ok) >= MIN_VALID and np.isfinite(e); return {"label": "*", **k, "estimate": e, "lo95": float(np.percentile(ok, 2.5)) if g else np.nan, "hi95": float(np.percentile(ok, 97.5)) if g else np.nan, "n_valid": len(ok)}


def acceptance(new, old):
    """new, old: {split: weighted F1}."""
    d = {s: abs(new[s] - old[s]) for s in SPLITS}; m = abs(np.mean([new[s] for s in RS]) - np.mean([old[s] for s in RS])); return {"difference": d, "largest_difference": max(d.values()), "mean_lesion_disjoint_difference": float(m), "reproduced": bool(max(d.values()) <= .02 and m <= .01)}


def committed():
    p = json.load(open(P1)); o = {a: {"released": next(q["wf1"] for q in p["released"]["per_split"] if q["arm"] == a)} for a in MODELS}
    for a in MODELS: o[a].update({f"rs{q['split']}": q["wf1"] for q in p["lesion_disjoint"]["per_split"] if q["arm"] == a}); assert set(o[a]) == set(SPLITS) and abs(np.mean([o[a][s] for s in RS]) - p["lesion_disjoint"]["points"][a]["wf1"]) < 1e-12
    return o


def evaluate(Z=None, OUT=OUT):
    private = Z is None; Z = {(a, s): dict(np.load(WORK / f"{a}_{s}.npz")) for a in MODELS for s in SPLITS} if private else Z; names = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz").groupby("label").diagnosis.first(); old = committed(); OUT.mkdir(parents=True, exist_ok=True); one = lambda n: np.ones((1, n)); R, PS, CM, C = [], [], [], []
    acc = {a: acceptance({s: float(from_counts(counts(Z[(a, s)]["y"], Z[(a, s)]["clean"].argmax(1), one(len(Z[(a, s)]["y"]))))["weighted_f1"][0]) for s in SPLITS}, old[a]) for a in MODELS}
    for a in MODELS:
        for s in SPLITS: z = Z[(a, s)]; assert (z["rows"] == Z[("R0", s)]["rows"]).all(); c = counts(z["y"], z["clean"].argmax(1), one(len(z["y"])))[0]; m = from_counts(c); PS.append({"label": "*", "model": a, "split": s, "images": len(z["y"]), "committed_weighted_f1": old[a][s], **{k: float(m[k]) for k in ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1")}, **{k: v for k, v in json.loads(str(z["info"])).items() if k in ("train", "C", "lam", "n_iter")}}); CM.append((a, s, c))
    cm = [{"label": "*", "model": a, "split": s, "true": names[i], "predicted": names[j], "images": int(c[i, j]), "row_share": float(c[i, j] / c[i].sum())} for a, s, c in CM + [(a, "five lesion-disjoint splits, summed", sum(c for b, s, c in CM if b == a and s in RS)) for a in MODELS] for i in range(K) for j in range(K)]
    for lab, S, cr in (("released", ("released",), False), ("lesion-disjoint, mean of five", RS, True)):
        D = [{"y": Z[("R0", s)]["y"], "lesion": Z[("R0", s)]["lesion"], **{a: Z[(a, s)]["clean"].argmax(1) for a in MODELS}} for s in S]; pt, T = bootstrap(D, MODELS, cr); nice = lambda m: nice_name(m, names)
        for a in MODELS:
            for m in pt[a]: R.append(row(pt[a][m], T[a][m], split=lab, quantity="value", model=a, measure=nice(m), splits_defined=int(sum(np.isfinite(from_counts(counts(z["y"], z[a], one(len(z["y"]))))[m][0]) for z in D))))
        for a, b in COMPARE:
            for m in ("accuracy", "balanced_accuracy", "weighted_f1", "macro_f1"): R.append(row(pt[a][m] - pt[b][m], T[a][m] - T[b][m], split=lab, quantity="paired difference", model=f"{a} - {b}", measure=nice(m)))
    V = ("clean", "inside", "outside"); arms = [f"{a}|{v}" for a in ("T4-9-Z", "WZ") for v in V]; D = []
    for s in RS: z, w = Z[("T4-9-Z", s)], Z[("WZ", s)]; k = np.isin(z["rows"], z["disc_rows"]); assert (z["disc_rows"] == w["disc_rows"]).all() and (z["marked"] == w["marked"]).all(); D.append({"y": z["y"][k], "lesion": z["lesion"][k], "marked": z["marked"], **{f"{a}|{v}": (q["clean"][k] if v == "clean" else q[v]).argmax(1) for a, q in (("T4-9-Z", z), ("WZ", w)) for v in V}})
    pt, T = bootstrap(D, arms, True); p4 = json.load(open(P4))["points"]; base = {"split": "lesion-disjoint, mean of five", "images": sum(len(z["y"]) for z in D), "marked": int(sum(z["marked"].sum() for z in D))}
    for q in arms:
        a, v = q.split("|")
        for m in ("accuracy", "weighted_f1"): C.append(row(pt[q][m], T[q][m], quantity="value", model=a, version="unmodified" if v == "clean" else f"disc {v}", measure=m, committed=p4[q]["wf1"] if m == "weighted_f1" else np.nan, **base))
    for v in V:
        for m in ("accuracy", "weighted_f1"): C.append(row(pt[f"T4-9-Z|{v}"][m] - pt[f"WZ|{v}"][m], T[f"T4-9-Z|{v}"][m] - T[f"WZ|{v}"][m], quantity="paired difference", model="T4-9-Z - WZ", version="unmodified" if v == "clean" else f"disc {v}", measure=m, **base))
    for a in ("T4-9-Z", "WZ"):
        for v in V[1:]:
            for m in ("accuracy", "weighted_f1"): C.append(row(pt[f"{a}|clean"][m] - pt[f"{a}|{v}"][m], T[f"{a}|clean"][m] - T[f"{a}|{v}"][m], quantity="loss (unmodified - disc)", model=a, version=f"disc {v}", measure=m, **base))
    if private: acc["R0"]["largest_probability_difference_from_committed_scores"] = r0_check(Z)
    for f, t in (("measures.csv", R), ("per_split.csv", PS), ("confusion_matrices.csv", cm), ("disc_test.csv", C)): pd.DataFrame(t).to_csv(OUT / f, index=False)
    if not private: return acc
    (OUT / "acceptance.json").write_text(json.dumps({"limits": {"split": .02, "mean of the lesion-disjoint splits": .01}, "metric": "weighted F1", "models": acc, "feasible_images": "12,115 here, 12,131 on the earlier machine (retrained lesion U-Net)", "bootstrap": {"seed": SEED, "draws": B}, "predictions_sha256": {f"{a}_{s}": sha(WORK / f"{a}_{s}.npz") for a in MODELS for s in SPLITS}}, indent=1)); print(json.dumps(acc, indent=1)); print("EVALUATED")


def nice_name(m, names): return f"{m.rsplit('_', 1)[0]}: {names[int(m[-1])]}" if m.startswith(("recall_", "precision_")) else m


def r0_check(Z):
    e = pd.read_csv(ROOT / "results/v7l_p1/e1_scores.csv.gz"); e = e[e.arm == "R0"]; img = pd.read_csv(DATA / "p26_panderm/bcn/BCN20000/bcn20000.csv").image; o = {}
    for s in SPLITS: q = e[e.split == s].set_index("image").loc[img.iloc[Z[("R0", s)]["rows"]]]; o[s] = float(np.abs(q[[f"p{k}" for k in range(K)]].to_numpy() - Z[("R0", s)]["clean"]).max())
    return o


# ------------------------------------------------------------------ per-image predictions (approved by the author on 2026-12-23, after the first report)
NINE = PRED / "A80_nine_class"; PROB = [f"p{k}" for k in range(K)]; VERSION = {"clean": "unmodified", "inside": "disc inside", "outside": "disc outside"}; NINE_COLUMNS = ["image", "study", "split", "model", "test_condition", "label", *PROB, "group"]


def check_nine(d):
    """Exactly the allowed columns, public image IDs, labels 0-8, nine probabilities that sum to 1, anonymous group numbers."""
    if list(d.columns) != NINE_COLUMNS: raise ValueError("columns not allowed or missing")
    if not all(IMAGE_ID.fullmatch(i) for i in d.image.astype(str).unique()): raise ValueError("an image ID is not a public ISIC ID")
    if not (pd.api.types.is_integer_dtype(d.group) and d.group.min() >= 0): raise ValueError("groups must be anonymous numbers")
    if not set(d.label) <= set(range(K)) or not np.allclose(d[PROB].to_numpy(float).sum(1), 1, atol=1e-5): raise ValueError("labels or probabilities")
    if not (set(d.study) == {"A80"} and set(d.split) <= set(SPLITS) and set(d.model) <= set(MODELS) and set(d.test_condition) <= set(VERSION.values())): raise ValueError("unknown value")
    return d


def export():
    e = pd.read_csv(ROOT / "results/v7l_p1/e0_manifest.csv.gz"); g = anonymous(e.lesion_id.astype(str)); T, info = [], {}
    for a in MODELS:
        for s in SPLITS:
            z = dict(np.load(WORK / f"{a}_{s}.npz")); q = e.iloc[z["rows"]]; assert (q.label.to_numpy() == z["y"]).all() and (q.lesion_id.astype(str).to_numpy() == z["lesion"]).all() and (q[s] == "test").all(); info[f"{a}_{s}"] = json.loads(str(z["info"])); base = pd.DataFrame({"image": q.isic_id.astype(str).to_numpy(), "study": "A80", "split": s, "model": a, "label": z["y"], "group": [g[i] for i in z["lesion"]]})
            for v, n in VERSION.items():
                if v in z: b = base if v == "clean" else base[np.isin(z["rows"], z["disc_rows"])].reset_index(drop=True); assert len(b) == len(z[v]); T.append(pd.concat([b.assign(test_condition=n), pd.DataFrame(z[v].astype(float), columns=PROB)], axis=1)[NINE_COLUMNS])
    d = check_nine(pd.concat(T, ignore_index=True)); h = write_gz(d, NINE / "bcn20000.csv.gz"); (NINE / "manifest.json").write_text(json.dumps({"code_commit": git("rev-parse", "HEAD"), "script": "scripts/replication/extensions/final_outputs/fo_bcn.py", "files": {"A80_nine_class/bcn20000.csv.gz": {"rows": len(d), "images": int(d.image.nunique()), "columns": NINE_COLUMNS, "sha256": h, "bytes": (NINE / "bcn20000.csv.gz").stat().st_size}}, "fits": info}, indent=1)); print("EXPORTED", len(d), d.image.nunique(), (NINE / "bcn20000.csv.gz").stat().st_size)


def from_committed():
    """The structure evaluate() works on, from the committed file alone."""
    M = json.load(open(NINE / "manifest.json")); p = NINE / "bcn20000.csv.gz"; assert sha(p) == M["files"]["A80_nine_class/bcn20000.csv.gz"]["sha256"]; d = check_nine(pd.read_csv(p, dtype={"image": str}, float_precision="round_trip")); Z = {}
    for (a, s), q in d.groupby(["model", "split"], sort=False):
        V = {v: q[q.test_condition == n] for v, n in VERSION.items()}; c = V["clean"]; z = Z[(a, s)] = {"rows": c.image.to_numpy(str), "y": c.label.to_numpy(), "lesion": c.group.map("{:06d}".format).to_numpy(str), "clean": c[PROB].to_numpy(), "info": json.dumps(M["fits"][f"{a}_{s}"])}
        if len(V["inside"]):
            z.update({v: V[v][PROB].to_numpy() for v in ("inside", "outside")}); z["disc_rows"] = V["inside"].image.to_numpy(str); assert (V["outside"].image.to_numpy(str) == z["disc_rows"]).all(); from wtss.synthetic import presence_vector
            z["marked"] = np.asarray(presence_vector([i + ".JPG" for i in V["inside"].image], (V["inside"].label == 0).astype(int).tolist(), 0, "test_rev"), bool)
    return Z


def recompute():
    import tempfile
    sys.path.insert(0, str(ROOT / "src"))
    with tempfile.TemporaryDirectory() as t:
        acc = evaluate(from_committed(), Path(t)); old = json.load(open(OUT / "acceptance.json"))["models"]; assert all(acc[a]["reproduced"] == old[a]["reproduced"] and abs(acc[a]["largest_difference"] - old[a]["largest_difference"]) < 1e-12 for a in MODELS)
        for f in ("measures.csv", "per_split.csv", "confusion_matrices.csv", "disc_test.csv"): a, b = pd.read_csv(Path(t) / f), pd.read_csv(OUT / f); pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-9); print(f, len(a), "rows equal")
    print("NINE_CLASS_RECOMPUTED")


if __name__ == "__main__": fit(*sys.argv[2:]) if sys.argv[1] == "fit" else globals()[sys.argv[1]]()
