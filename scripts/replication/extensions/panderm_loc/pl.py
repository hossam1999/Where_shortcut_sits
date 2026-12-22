"""A76 (PDLOC-20261222-v1): PanDerm's own linear probe in A74's disc test, against T4's saved predictions.  Registration: docs/extensions/panderm_loc_20261222/PROTOCOL.md.
A74's lc.py gives folds, renders, assignment, bootstrap and hashes; PanDerm's pinned copy gives get_encoder, the transform, train_linear_probe and linear_eval.py.
    GPU (between two A75 runs):  python pl.py parity HIBA    linear_eval.py unmodified on the released split and files; must be within 0.005 of results/final/step3_gate_HIBA.json
                                 python pl.py feats HIBA     one-view features of clean / inside / outside, every input checked against its audited hash
                                 python pl.py fit HIBA       P-in, P-out, P-clean, P-3v per fold on training rows only (test and validation features are never loaded into a fit)
    CPU:  python pl.py freeze | score HIBA (once, behind a marker) | stats HIBA | verify HIBA | write"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""; GPU = STAGE in ("parity", "feats", "fit")
if not GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(v, "4")
import functools, json, subprocess, time, types
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "loc_confirm")); import lc
assert Path(lc.__file__).resolve() == lc.ROOT / "scripts/replication/extensions/loc_confirm/lc.py"
PRIV = Path("/workspace/data/extensions/panderm_loc_20261222"); RES = lc.ROOT / "results/extensions/panderm_loc_20261222"; DOC = lc.ROOT / "docs/extensions/panderm_loc_20261222"
PD, CKPT = Path("/workspace/third_party/PanDerm/classification"), "/workspace/data/p26_panderm/ckpt/panderm_ll_data6_checkpoint-499.pth"; PD_COMMIT = "fd7a80748ba7fc3e203fed88f909f4689d0d6f24"; EXTRA = "/workspace/envs/pdl_extra"
ARMS = ("P-in", "P-out", "P-clean", "P-3v"); VERS = ("clean", "outside", "inside"); PARITY_TOL = 0.005; SEED_PROBE = 0        # seed 0: the value linear_eval.py passes, so the fits use the call the parity check covers
S3 = Path("/workspace/data/final/step3"); CSV = {"HIBA": "hiba", "MSKCC": "mskcc"}


@functools.lru_cache(None)
def panderm():
    """PanDerm's modules from the pinned, unmodified copy."""
    g = lambda *a: subprocess.run(["git", "-C", str(PD), *a], capture_output=True, text=True, check=True).stdout.strip(); assert g("rev-parse", "HEAD") == PD_COMMIT and not g("status", "--porcelain", "--untracked-files=no"), "PanDerm copy changed"
    for p in (EXTRA, str(PD)):
        if p not in sys.path: sys.path.append(p)
    from panderm_model.downstream.eval_features import linear_probe, logistic_regression
    assert all(Path(q.__file__).resolve().is_relative_to(PD) for q in (linear_probe, logistic_regression)); return linear_probe, logistic_regression


def table(ds): d = pd.read_csv(lc.PRIV / ds / "table.csv", dtype={"image": str, "group": str}); return d[d.feasible].reset_index(drop=True)


def check_a74(ds):
    """A74's private table is the frozen one."""
    c = json.load(open(lc.RES / "choices.json"))["datasets"][ds]; assert c["table_sha256"] == lc.sha_file(lc.PRIV / ds / "table.csv"), "A74 table changed"


def parity(ds):
    panderm(); od = PRIV / "parity" / ds; od.mkdir(parents=True, exist_ok=True); n = CSV[ds]; env = {**os.environ, "PYTHONPATH": EXTRA}
    r = subprocess.run([sys.executable, "linear_eval.py", "--batch_size", "256", "--model", "PanDerm_Large_LP", "--nb_classes", "2", "--percent_data", "1.0", "--num_workers", "8", "--csv_filename", "lp.csv", "--output_dir", str(od),
                        "--csv_path", str(S3 / ds / ds / f"{n}.csv"), "--root_path", str(S3 / ds / ds / "images") + "/", "--pretrained_checkpoint", CKPT], cwd=PD, env=env, capture_output=True, text=True); (od / "log.txt").write_text(r.stdout + "\n" + r.stderr)
    if r.returncode: raise SystemExit("PARITY_RUN_FAILED " + r.stderr[-1500:])
    from sklearn.metrics import roc_auc_score
    p = pd.read_csv(od / f"{n}.csv"); want = json.load(open(lc.ROOT / f"results/final/step3_gate_{ds}.json"))["their_code"]; got = parity_auroc(p, S3 / ds / ds / f"{n}.csv", roc_auc_score)
    o = {"dataset": ds, "auroc": got, "earlier": want, "difference": got - want, "limit": PARITY_TOL, "pass": bool(abs(got - want) <= PARITY_TOL), "their_printed": pd.read_csv(od / "lp.csv").iloc[-1].astype(str).to_dict()}
    (PRIV / f"parity_{ds}.json").write_text(json.dumps(o, indent=1)); print("PARITY", json.dumps(o), flush=True)
    if not o["pass"]: raise SystemExit(f"PARITY_FAILED {ds}")


def parity_auroc(p, csv, auc):
    """AUROC from the per-image file linear_eval.py writes, joined by file name to the released labels."""
    t = pd.read_csv(csv, low_memory=False); t = t[t.split == "test"].set_index("image").binary_label; k = next(c for c in p.columns if p[c].astype(str).isin(t.index).all()); col = prob1(p); assert len(p) == len(t) and p[k].is_unique; return float(auc(t.loc[p[k].astype(str)].to_numpy(), p[col].to_numpy(float)))


def prob1(p):
    """Column holding the probability of class 1 in the file of PanDerm's get_eval_metrics."""
    c = [q for q in p.columns if "prob" in q.lower()]; return c[-1] if c else p.columns[-1]


def feats(ds):
    import torch; assert torch.cuda.is_available(); torch.cuda.init(); panderm(); cwd = os.getcwd(); os.chdir(PD); from models.builder import get_encoder
    m, tf = get_encoder(types.SimpleNamespace(pretrained_checkpoint=CKPT), "PanDerm_Large_LP"); os.chdir(cwd); m = m.cuda().eval()
    sys.path[:0] = [str(lc.REP / "p27_padufes"), str(lc.ROOT / "src")]; import evaluate as P27; from wtss.utils import MEAN_RGB; from PIL import Image; lc.check_modules("evaluate"); check_a74(ds); d = table(ds); od = PRIV / ds; od.mkdir(parents=True, exist_ok=True); rows = list(d.itertuples())
    class D(torch.utils.data.Dataset):
        def __init__(s, v): s.v = v
        def __len__(s): return len(rows)
        def __getitem__(s, i):
            q = rows[i]; a = lc.version(np.load(q.clean), lc.xy_of(q, s.v) if s.v != "clean" else None, s.v, P27.render, None, MEAN_RGB)
            if lc.sha_array(a) != (q.clean_sha1 if s.v == "clean" else getattr(q, "sha_" + s.v)): raise RuntimeError(f"{q.image} {s.v}: input differs from the audited array")
            return tf(Image.fromarray(a))
    for v in VERS:
        t0 = time.time(); out = []
        with torch.inference_mode():
            for x in torch.utils.data.DataLoader(D(v), batch_size=128, num_workers=8): out.append(m.forward_features(x.cuda(), is_train=False).float().cpu().numpy())
        X = np.concatenate(out); assert X.shape == (len(d), 1024) and np.isfinite(X).all(); np.savez(od / f"{v}.npz", keys=d.image.to_numpy().astype(str), X=X); print("FEATS", ds, v, X.shape, f"{time.time() - t0:.0f}s", lc.sha_file(od / f"{v}.npz"), flush=True)


def load(ds):
    d = table(ds); X = {}
    for v in VERS: z = np.load(PRIV / ds / f"{v}.npz"); assert (z["keys"] == d.image.to_numpy().astype(str)).all(); X[v] = z["X"]
    return d, X


def with_disc(X, v, rows, pres):
    """Rows in order; rows[pres] take the version with the disc at v, the others stay clean."""
    A = X["clean"][rows].copy()
    if v != "clean": A[pres] = X[v][rows[pres]]
    return A


def train_set(d, X, k, arm):
    """(features, labels, row numbers) of a classifier's training set in fold k: the three training folds only."""
    r = lc.split_rows(d.fold.to_numpy(), k)["train"]; y = d.y.to_numpy().astype(int)[r]; p = d.pres_corr.to_numpy().astype(bool)[r]
    if arm == "P-3v": return np.concatenate([X[v][r] for v in ("clean", "inside", "outside")]), np.tile(y, 3), np.tile(r, 3)
    return with_disc(X, {"P-in": "inside", "P-out": "outside", "P-clean": "clean"}[arm], r, p), y, r


def fit(ds):
    import torch; LP, _ = panderm(); d, X = load(ds); t0 = time.time()
    for k in range(lc.K_FOLDS):
        W = {}
        for arm in ARMS:
            A, y, r = train_set(d, X, k, arm); assert not np.isin(r, lc.split_rows(d.fold.to_numpy(), k)["test"]).any()
            c = LP.train_linear_probe(torch.from_numpy(np.ascontiguousarray(A)), torch.from_numpy(y), None, None, max_iter=1000, verbose=False, seed=SEED_PROBE); w, b = c.logreg.weight.detach().cpu().numpy(), c.logreg.bias.detach().cpu().numpy()
            assert np.isfinite(w).all() and np.isfinite(b).all() and abs(c.C - 20.48) < 1e-9; W[f"{arm}|w"], W[f"{arm}|b"] = w, b; print("FIT", ds, k, arm, A.shape, f"{time.time() - t0:.0f}s", flush=True)
        np.savez(PRIV / ds / f"weights_fold{k}.npz", **W)
    print("FIT_DONE", ds, flush=True)


def probs(w, b, A):
    """PanDerm's LogisticRegression.predict_proba with the saved weights (float32, CPU)."""
    import torch; _, LR = panderm(); c = LR.LogisticRegression(C=20.48, max_iter=1000, verbose=False, random_state=0); c.device = torch.device("cpu"); c.logreg = torch.nn.Linear(w.shape[1], w.shape[0]); c.logreg.load_state_dict({"weight": torch.from_numpy(w), "bias": torch.from_numpy(b)})
    with torch.no_grad(): return c.predict_proba(torch.from_numpy(np.ascontiguousarray(A))).numpy()


def predict_fold(d, X, k, W):
    te = lc.split_rows(d.fold.to_numpy(), k)["test"]; pres = d.pres_rev.to_numpy().astype(bool)[te]; out = []
    for arm in ARMS:
        for v in VERS: P = probs(W[f"{arm}|w"], W[f"{arm}|b"], with_disc(X, v, te, pres)); out.append(pd.DataFrame({"fold": k, "classifier": arm, "version": v, "image": d.image.to_numpy()[te], "group": d.group.to_numpy()[te], "label": d.y.to_numpy().astype(int)[te], "marked": pres, "p0": P[:, 0], "p1": P[:, 1]}))
    return pd.concat(out)


def git(*a): return subprocess.run(["git", *a], cwd=lc.ROOT, capture_output=True, check=True).stdout


def freeze():
    RES.mkdir(parents=True, exist_ok=True); o = RES / "choices.json"; assert not o.exists() and not (RES / "scored").exists(); code = sorted((lc.ROOT / "scripts/replication/extensions/panderm_loc").glob("*.py"))
    assert not git("status", "--porcelain", "--", *map(str, code), str(DOC / "PROTOCOL.md")), "commit the code first"; a74 = json.load(open(lc.RES / "choices.json"))["datasets"]
    ch = {"study": "A76 PDLOC-20261222-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(DOC / "PROTOCOL.md"), "code_sha256": {str(c.relative_to(lc.ROOT)): lc.sha_file(c) for c in code},
          "panderm_commit": PD_COMMIT, "panderm_weights_sha256": lc.sha_file(CKPT), "probe": {"function": "train_linear_probe", "max_iter": 1000, "cost": 20.48, "seed": SEED_PROBE, "view": "one, Resize 256 + CenterCrop 224"}, "datasets": {}}
    for ds in lc.DATASETS:
        check_a74(ds); ch["datasets"][ds] = {"parity": json.load(open(PRIV / f"parity_{ds}.json")), "a74_table_sha256": a74[ds]["table_sha256"], "a74_predictions_sha256": lc.sha_file(lc.PRIV / ds / "predictions.csv.gz"), "visible_subset_sha256": lc.sha_file(lc.PRIV / ds / "visible_subset.csv"),
            "features_sha256": {v: lc.sha_file(PRIV / ds / f"{v}.npz") for v in VERS}, "weights_sha256": {f"fold{k}": lc.sha_file(PRIV / ds / f"weights_fold{k}.npz") for k in range(lc.K_FOLDS)}}
    o.write_text(json.dumps(ch, indent=1)); print("FROZEN", ch["code_commit"])


def score(ds):
    rel = (RES / "choices.json").relative_to(lc.ROOT); git("fetch", "-q", "origin", lc.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (lc.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"
    ch = json.load(open(lc.ROOT / rel)); c = ch["datasets"][ds]; assert ch["protocol_sha256"] == lc.sha_file(DOC / "PROTOCOL.md") and all(lc.sha_file(lc.ROOT / f) == h for f, h in ch["code_sha256"].items()), "code or protocol changed"
    assert all(ch["datasets"][q]["parity"]["pass"] for q in lc.DATASETS) and c["a74_predictions_sha256"] == lc.sha_file(lc.PRIV / ds / "predictions.csv.gz") and c["features_sha256"] == {v: lc.sha_file(PRIV / ds / f"{v}.npz") for v in VERS}
    assert c["weights_sha256"] == {f"fold{k}": lc.sha_file(PRIV / ds / f"weights_fold{k}.npz") for k in range(lc.K_FOLDS)}; check_a74(ds); d, X = load(ds); W = [dict(np.load(PRIV / ds / f"weights_fold{k}.npz")) for k in range(lc.K_FOLDS)]
    mk = RES / "scored" / f"{ds}.started"; mk.parent.mkdir(exist_ok=True); o = PRIV / ds / "predictions.csv.gz"; assert not o.exists()
    with open(mk, "x") as f: f.write(time.strftime("%F %T UTC", time.gmtime()) + "\n")
    P = pd.concat([predict_fold(d, X, k, W[k]) for k in range(lc.K_FOLDS)]); assert np.isfinite(P[["p0", "p1"]]).all(axis=None); P.to_csv(o, index=False); print("SCORED", ds, len(P), lc.sha_file(o), flush=True)


# ------------------------------------------------------------------ analysis (saved predictions only)
PRIMARY = ("T4 - P-in, disc inside", ("T4", "inside"), ("P-in", "inside"))
SECONDARY = [("T4 - P-out, disc outside", ("T4", "outside"), ("P-out", "outside")), ("T4 - P-clean, clean images", ("T4", "clean"), ("P-clean", "clean")), ("T4 - P-clean, disc inside", ("T4", "inside"), ("P-clean", "inside")),
             ("T4 - P-clean, disc outside", ("T4", "outside"), ("P-clean", "outside")), *[(f"T4 - P-3v, {n}", ("T4", v), ("P-3v", v)) for v, n in (("clean", "clean images"), ("inside", "disc inside"), ("outside", "disc outside"))],
             ("P-3v - P-in, disc inside", ("P-3v", "inside"), ("P-in", "inside"))] + [(f"location loss {c} (outside - inside)", (c, "outside"), (c, "inside")) for c in ("P-in", "P-out", "P-clean", "P-3v", "T4")]
SUBSET = [q for q in SECONDARY if "outside" in (q[1][1], q[2][1]) and not q[0].startswith("location") or "P-3v" in q[0] and not q[0].startswith("location")]


def verdict(d, min_valid=lc.MIN_VALID):
    lo, hi, n = lc.interval(d, lc.LEVEL_FAMILY); return lo, hi, "no verdict" if n < min_valid else "T4 higher" if lo > 0 else "T4 lower" if hi < 0 else "not separated"


def t4_rows(ds):
    P = pd.read_csv(lc.PRIV / ds / "predictions.csv.gz", dtype={"image": str, "group": str}); return P[(P.classifier == "T4") & P.version.isin(VERS)]


def analysis(boot, P, primary=True, n=lc.N_BOOT, contrasts=SECONDARY):
    """P: long table with the four probes and T4.  AUROC per fold, mean of folds, one FoldBoot (A74's class and seed) for every classifier and version."""
    ref, folds, pr = None, None, {}
    for (c, v), g in P.groupby(["classifier", "version"], sort=False):
        L = [g[g.fold == k] for k in range(lc.K_FOLDS)]; key = [q[["image", "group", "label"]].astype(str).to_numpy() for q in L]; assert all(q.image.is_unique for q in L)
        if ref is None: ref = key; folds = [(q.label.to_numpy().astype(int), q.group.astype(str).to_numpy()) for q in L]
        assert all(a.shape == b.shape and (a == b).all() for a, b in zip(ref, key)), "rows differ between classifiers"; pr[(c, v)] = [q[["p0", "p1"]].to_numpy(float) for q in L]
    assert set(pr) == {(c, v) for c in ARMS + ("T4",) for v in VERS}; FB = boot.FoldBoot(folds, B=n, seed=lc.SEED); pf = {q: [boot.point(y, p)["auroc"] for (y, _), p in zip(folds, ps)] for q, ps in pr.items()}
    D = {q: np.asarray(FB.dist(ps)["auroc"], float) for q, ps in pr.items()}; M = {q: float(np.mean(v)) for q, v in pf.items()}; ci = lambda x: dict(zip(("lo95", "hi95", "n_valid"), lc.interval(x, 95))); rows = []; per = []
    for (c, v), e in M.items(): rows.append({"label": "*", "kind": "auroc", "quantity": "auroc", "classifier": c, "version": v, "estimate": e, **ci(D[(c, v)])}); per += [{"label": "*", "fold": k, "quantity": "auroc", "classifier": c, "version": v, "value": x} for k, x in enumerate(pf[(c, v)])]
    for kind, (q, a, b) in ([("primary", PRIMARY)] if primary else []) + [("secondary", s) for s in contrasts]:
        x = D[a] - D[b]; r = {"label": "*", "kind": kind, "quantity": q, "classifier": "", "version": "", "estimate": M[a] - M[b], **ci(x)}
        if kind == "primary": r.update(zip(("lo975", "hi975", "result"), verdict(x)))
        rows.append(r); per += [{"label": "*", "fold": k, "quantity": q, "classifier": "", "version": "", "value": s - t} for k, (s, t) in enumerate(zip(pf[a], pf[b]))]
    return {"rows": rows, "per_fold": per, "images": sum(map(len, ref)), "melanoma": int(sum(y.sum() for y, _ in folds)), "groups": len({g for _, q in folds for g in q})}


def compute(ds):
    m = lc.cpu_mods(); m.torch.set_num_threads(4); P = pd.concat([pd.read_csv(PRIV / ds / "predictions.csv.gz", dtype={"image": str, "group": str}), t4_rows(ds)]); s = pd.read_csv(lc.PRIV / ds / "visible_subset.csv", dtype={"image": str}); keep = s[s.keep]
    sub = analysis(m.boot, P[P.image.isin(set(keep.image))], primary=False, contrasts=SUBSET); sub["marked"] = int(keep.marked.sum()); sub["marked_melanoma"] = int(keep.y[keep.marked].sum()); return {"all": analysis(m.boot, P), "visible": sub}


def write():
    R, F, md = [], [], []; f = lambda r, a="lo95", b="hi95": f"{r['estimate']:.3f} [{r[a]:.3f}, {r[b]:.3f}]"
    for ds in lc.DATASETS:
        S = json.load(open(PRIV / f"stats_{ds}.json"))
        for part, s in S.items(): R += [{"dataset": ds, "images_used": part, **r} for r in s["rows"]]; F += [{"dataset": ds, "images_used": part, **r} for r in s["per_fold"]]
        a, u = S["all"], S["visible"]; g = lambda s, c, v: next(r for r in s["rows"] if r["classifier"] == c and r["version"] == v); p = next(r for r in a["rows"] if r["kind"] == "primary")
        md += [f"### {ds}\n", f"{a['images']:,} test images, {a['melanoma']:,} melanomas, {a['groups']:,} groups.\n", "| Label | Classifier | Clean | Disc outside | Disc inside |", "|---|---|---|---|---|"] + [f"| * | {c} | " + " | ".join(f(g(a, c, v)) for v in VERS) + " |" for c in ARMS + ("T4",)]
        md += ["", "| Label | Contrast (AUROC) | Estimate [interval] | Result |", "|---|---|---|---|", f"| * | **Primary: {p['quantity']}** | {f(p, 'lo975', 'hi975')} (97.5 %) | {p['result']} |"] + [f"| * | {r['quantity']} | {f(r)} (95 %) | |" for r in a["rows"] if r["kind"] == "secondary"]
        md += ["", f"Visible-disc subset: {u['images']:,} images, {u['melanoma']:,} melanomas, {u['marked']:,} marked ({u['marked_melanoma']} melanomas).\n", "| Label | Contrast (AUROC) | Estimate [95 % interval] |", "|---|---|---|"] + [f"| * | {r['quantity']} | {f(r)} |" for r in u["rows"] if r["kind"] == "secondary"] + [""]
    pd.DataFrame(R).to_csv(RES / "results.csv", index=False); pd.DataFrame(F).to_csv(RES / "per_fold.csv", index=False); (PRIV / "tables.md").write_text("\n".join(md)); print("\n".join(md))


def stats(ds): o = PRIV / f"stats_{ds}.json"; assert not o.exists(); o.write_text(json.dumps(compute(ds), indent=1)); print("STATS_DONE", ds)


def verify(ds): assert json.loads(json.dumps(compute(ds))) == json.load(open(PRIV / f"stats_{ds}.json")), "differs"; print("IDENTICAL", ds)


if __name__ == "__main__": PRIV.mkdir(parents=True, exist_ok=True); globals()[{"parity": "parity", "feats": "feats", "fit": "fit", "freeze": "freeze", "score": "score", "stats": "stats", "verify": "verify", "write": "write"}[STAGE]](*sys.argv[2:])
