"""A80 Part 3, step 1: scores of the frozen classifiers on their own validation sets (needed for the second threshold).   python fo_val.py A74_HIBA | A74_MSKCC | A75_T4 | A75_CPT | A76 | A77 | A79 | join
Nothing is selected.  Checks: A74's refitted classifiers equal the recorded weight hashes; every stored classifier reproduces the validation AUROC recorded at its selection; A75's refitted T4 reproduces its saved test scores.
Own validation set: the images on which the study chose the setting.  T4 (and T0, T1-T3): validation images with the disc at both positions, both copies pooled, as in its selection.  A76 used no validation set: its probes get the validation fold in the version of their training (P-3v: all three versions)."""
import os, sys
TASK = sys.argv[1] if len(sys.argv) > 1 else ""
if TASK != "A75_CPT": os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4" if TASK.startswith("A74") else "3"          # A74: 4 threads as in its frozen run, so that the weight hashes can be equal
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fo import *
sys.path[:0] = [str(EXT / d) for d in ("loc_confirm", "natural19", "cpt", "hair_location", "panderm_loc")]; OUT = DATA / "final_outputs/val"; NOEXT = lambda s: pd.Series(np.asarray(s).astype(str)).str.replace(r"\.\w+$", "", regex=True).to_numpy()


def frame(study, ids, y, s, model, train, test, **k): return pd.DataFrame({"image": NOEXT(ids), "study": study, **k, "model": model, "train_condition": train, "test_condition": test, "label": np.asarray(y).astype(int), "score": np.asarray(s, float)})


def auc(y, s): from sklearn.metrics import roc_auc_score; return float(roc_auc_score(y, s))


def A74(ds):
    import lc, lc_score; m = lc.cpu_mods(); m.torch.set_num_threads(4); ch = json.load(open(lc.RES / "choices.json"))["datasets"][ds]; F = lc.load_feats(ds); out = []; from fo_predictions import TRAIN
    for f in ch["folds"]:
        k = f["fold"]; H = lc_score.fit_fold(m, F, k, f["choices"]); va = lc.split_rows(F.fold, k)["val"]; y = F.y[va]; g = F.group[va]                 # fit_fold asserts the recorded weight hashes
        for n, v in (("A1-in", "inside"), ("A1-out", "outside")): p = H[n].predict_proba(F.masked(v, va, F.corr[va]))[:, 1]; assert abs(auc(y, p) - f["choices"][n]["val_auroc"]) < 1e-9; out.append(frame("A74", F.ids[va], y, p, n, TRAIN[n], f"validation, disc {v}", fold=k))
        S = m.St.a8_sets("loc_confirm", raw=[lc.raw_split(F, k, False)])[0]
        for n in ("T4", "T0"):
            h, tf = H[n]; a = []
            for v in lc.POS: B, yv = S["val"][v]; assert (yv == y).all(); p = h.predict_proba(tf(B))[:, 1]; a.append(auc(y, p)); out.append(frame("A74", F.ids[va], y, p, n, TRAIN[n], f"validation, disc {v}", fold=k))
            assert abs(np.mean(a) - f["choices"][n]["val_mean_auroc"]) < 1e-9
        print(ds, "fold", k, "ok", flush=True)
    return pd.concat(out)


def A75_T4():
    import cp_t4 as T, cp_core as C, lc; m = lc.cpu_mods(); m.torch.set_num_threads(3); raw = m.St.a8_raw_splits("cbd"); old = pd.read_csv(T.OUT / "t4_predictions.csv.gz"); out = []
    for k, r in zip(C.SPLITS, raw):
        S = m.St.a8_sets("cbd", [r])[0]; h, tf, _ = m.St.fit8("T4", S, T.C_T4, T.LAMBDA[k - 1]); q = old[old.split == k]; p = h.predict_proba(tf(m.St._w("cbd224", list(q.image))))[:, 1]; d = float(np.abs(p - q.p1).max()); assert d < 1e-9, d
        for v in lc.POS: B, y = S["val"][v]; out.append(frame("A75", np.asarray(r["ids"])[r["va"]], y, h.predict_proba(tf(B))[:, 1], "T4", "one fit", f"validation, disc {v}", split=k))
        print("A75 T4 split", k, "refit equals the saved test scores, max difference", d, flush=True)
    return pd.concat(out)


def A75_CPT():
    import cp_train as T, cp_score as Q, cp_core as C; T.precision(); m, _ = T.new(0, "cuda"); val, out = {}, []
    for v, k, s in Q.RUNS:
        if k not in val: D = C.TrainingData(k); val[k] = (*T.val_batch(D, "cuda"), D.va.image.to_numpy())
        Q.load_run(m, Q.rdir(v, k, s) / "best.pt"); z = T.scores(m, val[k][0]); a = json.load(open(Q.rdir(v, k, s) / "done.json"))["best"]["val_auroc"]; assert abs(auc(val[k][1], z) - a) < 1e-9; out.append(frame("A75", val[k][2], val[k][1], z, f"CPT variant {v}", f"seed {s}", "validation", split=k))
    return pd.concat(out)


def A76():
    import pl, lc; out = []; from fo_predictions import TRAIN
    for ds in lc.DATASETS:
        d, X = pl.load(ds); y = d.y.to_numpy().astype(int); corr = d.pres_corr.to_numpy().astype(bool)
        for k in range(lc.K_FOLDS):
            W = dict(np.load(pl.PRIV / ds / f"weights_fold{k}.npz")); va = lc.split_rows(d.fold.to_numpy(), k)["val"]
            for arm, V in (("P-in", ("inside",)), ("P-out", ("outside",)), ("P-clean", ("clean",)), ("P-3v", ("clean", "inside", "outside"))):
                for v in V: A = X[v][va] if arm == "P-3v" else pl.with_disc(X, v, va, corr[va]); out.append(frame(f"A76", d.image.to_numpy()[va], y[va], pl.probs(W[f"{arm}|w"], W[f"{arm}|b"], A)[:, 1], arm, TRAIN[arm], "validation, " + ("unmodified" if v == "clean" else f"disc {v}"), fold=k).assign(ds=ds))
    return pd.concat(out)


def heads(study, R, nm, m, S, arms, ch, direc, N, train, key, view=None):
    """Validation scores of the packed classifiers of one selection task."""
    out = []; y = R["y"][R["va"]]; ids = np.asarray(R["ids"])[R["va"]]
    for a in arms:
        P = dict(np.load(direc / f"{nm}_{a}.npz")); c = ch[a]; s = []
        if a[0] == "T":
            for v in ("inside", "outside"): B, yv = S["val"][v]; p = N.predict(m, P, B); s.append(auc(yv, p)); out.append(frame(study, ids, yv, p, a, train, f"validation, disc {v}", **key))
        else: p = N.predict(m, P, R["clean"](R["va"])); s.append(auc(y, p)); out.append(frame(study, ids, y, p, a, train, "validation", **key))
        assert abs(np.mean(s) - c["val_auroc"]) < 1e-9, (nm, a, s, c["val_auroc"])
    return out


def A77():
    import n19 as N, n19_run as R7; m = N.lc.cpu_mods(); m.torch.set_num_threads(3); T = pd.read_csv(N.PRIV / "table.csv", dtype={"image": str}); feas = set(T.image[T.feasible]); ch = json.load(open(N.RES / "choices.json"))["sets"]; st = N.Store.load(); out = []
    for b, k in N.SETS: nm = N.name(b, k); R = N.raw_split(N.split_set(b, k), st, feas, nm); va = R["va"]; S = {"val": {v: (m.X.env_blocks(R["clean"], R["disc"], va, np.asarray(R["pres_va"], bool), v), R["y"][va]) for v in N.lc.POS}}; out += heads("A77", R, nm, m, S, N.ARMS, ch[nm]["choices"], R7.HEADS, N, f"bias {b}", {"split": k}); print(nm, "ok", flush=True)
    return pd.concat(out)


def A79():
    import hl as H, hl_run as R9; N = H.N; m = H.lc.cpu_mods(); m.torch.set_num_threads(3); E = H.load_design(); T = pd.read_csv(H.PRIV / "place.csv", dtype={"image": str}); feas = set(T.image[T.feasible]); ch = json.load(open(H.RES / "choices.json"))["sets"]; ids = {i for k in range(5) for t in H.POSITIONS for s in ("train", "val") for i in E[("main", k, f"{s}_{t}")].image}; st = H.Store.load(("clean", "masked") + H.POSITIONS, ids); out = []
    for k in range(5):
        for t in H.POSITIONS:
            nm = R9.name("main", k, t); tr, va = E[("main", k, f"train_{t}")], E[("main", k, f"val_{t}")]
            for a in H.ARMS:
                R = H.raw(tr, va, st, nm, feasible=feas) if a == "T4" else H.raw(tr, va, st, nm, view="masked" if a[0] == "M" else "clean"); q = R["va"]; S = {"val": {v: (m.X.env_blocks(R["clean"], R["disc"], q, np.asarray(R["pres_va"], bool), v), R["y"][q]) for v in H.lc.POS}} if a == "T4" else None; out += heads("A79", R, nm, m, S, [a], ch[nm]["choices"], R9.HEADS, N, f"hair {t}", {"fold": k})
            print(nm, "ok", flush=True)
    return pd.concat(out)


def join():
    """Committed copies: the same columns as Part 1, groups numbered as there, in results/predictions/validation/."""
    M = json.load(open(PRED / "manifest.json"))["files"]; g = {}; R = {}
    for f in M:
        d = pd.read_csv(PRED / f, dtype={"image": str})
        if "group" in d: g[f] = dict(zip(d.image, d.group))
    T = {"A74_HIBA": "A74_loc_confirm/HIBA.csv.gz", "A74_MSKCC": "A74_loc_confirm/MSKCC.csv.gz"}; src = {k: pd.read_csv(OUT / f"{k}.csv.gz", dtype={"image": str, "score": str}) for k in ("A74_HIBA", "A74_MSKCC", "A75_T4", "A75_CPT", "A76", "A77", "A79") if (OUT / f"{k}.csv.gz").exists()}; print("sources", sorted(src)); F = {k: src[k].assign(group=src[k].image.map(g[T[k]])) for k in T if k in src}
    a = src["A76"]; F.update({f"A76_{ds}": a[a.ds == ds].drop(columns="ds").assign(group=lambda d, ds=ds: d.image.map(g[f"A74_loc_confirm/{ds}.csv.gz"])) for ds in ("HIBA", "MSKCC")}); F["A75"] = pd.concat([src["A75_CPT"], src["A75_T4"]]); F["A77"] = src["A77"]; F["A79_main_design"] = src["A79"]
    for k, d in F.items():
        if "group" in d: assert d.group.notna().all(); d = d.astype({"group": int})
        d = d[[c for c in COLUMNS if c in d]].reset_index(drop=True); check_table(d); R[f"validation/{k}.csv.gz"] = {"rows": len(d), "images": int(d.image.nunique()), "columns": list(d.columns), "sha256": write_gz(d, PRED / f"validation/{k}.csv.gz"), "bytes": (PRED / f"validation/{k}.csv.gz").stat().st_size}; print(k, len(d), R[f"validation/{k}.csv.gz"]["bytes"])
    (PRED / "validation/manifest.json").write_text(json.dumps({"script": "scripts/replication/extensions/final_outputs/fo_val.py", "code_commit": git("rev-parse", "HEAD"), "files": R}, indent=1))


if __name__ == "__main__":
    if TASK == "join": join()
    else: t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); d = A74(TASK[4:]) if TASK.startswith("A74_") else globals()[TASK](); assert np.isfinite(d.score).all(); d.to_csv(OUT / f"{TASK}.csv.gz", index=False); print("VAL_DONE", TASK, len(d), f"{time.time() - t0:.0f}s", flush=True)
