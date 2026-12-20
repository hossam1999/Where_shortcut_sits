"""A73 X3 (docs/extensions/x3/REGISTRATION.md): one candidate, class-balanced within-original tilted cross-entropy on the frozen T4 transform,
with the fixed controls T4, T4-prior and balanced.  Exploratory ("x"), reused data, CPU only, cached features.

    python x3_run.py preflight   # alignment, T4 choices, flag supports, synthetic benchmark (no real-label fit)
    python x3_run.py score       # once, after the registration is on the remote: per split T4 refit + parity (< 1e-9), then balanced / X3
    python x3_run.py regen       # every table and the decision from saved predictions, exact comparison

Adapter (unchanged): x3_head (Head, fit_on_t4, training_prior_adjust, check_triplets), x3_eval (paired, decide).  Helpers: the frozen X2 runner
(x2_run.py, loaded by file path under a unique module name; corrected import isolation), am. 17 stages (fit8, a8 sets), X1 bootstrap / tables.
"""
import os, sys, json, time, hashlib
from pathlib import Path
import importlib.util as ilu
CMD = sys.argv[1] if len(sys.argv) > 1 else "help"
HERE = Path(__file__).resolve().parent; X2DIR = HERE.parent / "x2"


def _load(name, path):
    sp = ilu.spec_from_file_location(name, path); m = ilu.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


sys.argv = ["x2_run.py", f"x3_{CMD}"]
XR = _load("x2_run_frozen_x3", X2DIR / "x2_run.py")
H = _load("x3_adapter_head", HERE / "x3_head.py"); EV3 = _load("x3_adapter_eval", HERE / "x3_eval.py")
assert "evaluate" not in sys.modules
x1, X, R = XR.x1, XR.X, XR.R
import numpy as np, pandas as pd                                                    # noqa: E402
from scipy.special import logsumexp                                                # noqa: E402
assert H.core is X and EV3.core is X, "adapter must use the intended A8 core module"

PRIV4 = Path("/workspace/data/extensions/x3"); RES4 = R.ROOT / "results/extensions/x3"; DOC4 = R.ROOT / "docs/extensions/x3"
STATUS4 = DOC4 / "STATUS.md"; REG4 = DOC4 / "REGISTRATION.md"; LOCK4 = PRIV4 / "run_x3.lock"; POS = XR.POS
DS = ("pad", "bcn", "cbd"); ARMS3 = ("T4", "T4-prior", "balanced", "X3"); DESC = ("T2", "presence")    # presence = saved X2-A
EST_H = {"preflight": 0.2, "score": 1.4, "regen": 0.5}


def status(msg):
    line = f"- {time.strftime('%F %H:%M', time.gmtime())} UTC — {msg}"; print(line, flush=True); DOC4.mkdir(parents=True, exist_ok=True)
    with open(STATUS4, "a") as f: f.write(line + "\n")


def gate(stage, rest):
    ok, info = R.budget_ok(EST_H[stage], other_hours=sum(EST_H[s] for s in rest) + 0.5)     # + 0.5 h closeout and reporting
    print("gate", stage, ok, info, flush=True)
    if not ok: status(f"X3 {stage} SKIPPED by the budget gate {info}; completed work preserved; closeout follows"); sys.exit(2)


def sha_file(p): return hashlib.sha1(Path(p).read_bytes()).hexdigest()
def code_hashes(): return {f.name: sha_file(f) for f in sorted(HERE.glob("*.py"))}


def t4_choices():
    out = {}
    for st in ("a8", "a8_p3"):
        for c in json.load(open(R.ROOT / f"results/extensions/a7_a8_pad/choices_{st}.json"))["choices"]:
            if c.get("arm") == "T4" and c.get("dataset") in DS: out[(c["dataset"], c["split"])] = c
    return out


def sets(ds):
    import data as Dt                                                               # noqa: F401  (paths for common / vf)
    return XR.p1b_sets(ds)


def flag_support(ds, S):
    """T4's eligible columns (triplet rule, as frozen) and supports counted in distinct training originals."""
    import vf as VFm
    Bt, yt, orig, var, A = S["trip"]; n = S["n_orig"]; used = [int(j) for j in VFm.eligible(A, yt)]; y0 = yt[:n]; A0 = A[:n]
    import data as Dt
    names = ["presence"] + (list(Dt.p16_data().ARTS) if ds == "cbd" else list(__import__("common").FLAGS) if ds == "bcn" else [])
    sup = {names[j]: {f"y{c}_{w}": int(((A0[:, j] == v) & (y0 == c)).sum()) for c in (0, 1) for w, v in (("with", 1), ("without", 0))} for j in range(1, A.shape[1])}
    sup["presence"] = "per view (clean 0, disc views 1): every original has both values"
    return {"t4_eligible": [names[j] for j in used], "support_distinct_originals": sup,
            "x2cd_rule_would_exclude": [nm for nm, s in sup.items() if isinstance(s, dict) and min(s.values()) < 3]}


# ------------------------------------------------------------------ preflight
def preflight():
    gate("preflight", ("score", "regen"))
    import data as Dt, shutil
    Dt.cpu_leace(); CH = t4_choices(); rep = {"t": time.strftime("%F %H:%M UTC", time.gmtime()), "code_sha1": code_hashes(), "x2_run_sha1": sha_file(X2DIR / "x2_run.py"), "splits": []}
    rep["machine"] = {"mem_available_gb": round(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30, 1), "disk_free_gb": round(shutil.disk_usage("/workspace").free / 2 ** 30, 1), "cpu_quota": open("/sys/fs/cgroup/cpu.max").read().strip()}
    for ds in DS:
        raw, ss = sets(ds); fo, P, IV, _ = XR.load_P(f"disc_{ds}"); sv = x1._saved8(ds)
        for j, (Sr, S) in enumerate(zip(raw, ss)):
            c = CH[(ds, S["split"])]; _, yt, orig, var, A = S["trip"]; pairs = H.check_triplets(yt, orig, var); n = S["n_orig"]
            idt = np.asarray(S["test"]["clean"][3]).astype(str); q = sv[(sv.split == S["split"]) & (sv.arm == "T4") & (sv.position == "clean")]
            r = {"dataset": ds, "split": S["split"], "C": c["C"], "lambda": c["lambda"], "status": c["status"], "n_train_originals": n,
                 "train_prevalence_originals": float(yt[pairs[:, 0]].mean()), "view_codes": np.unique(var).tolist(),
                 "test_rows_equal_x2": bool((np.asarray(S["test"]["clean"][1]) == fo[j][0]).all() and (np.asarray(S["test"]["clean"][2]).astype(str) == np.asarray(fo[j][1]).astype(str)).all()),
                 "iv_equal_x2": bool(all((np.asarray(S["test"][v][4]) == IV[v][j]).all() for v in POS)),
                 "t4_saved_rows_equal": bool(len(q) == len(idt) and (q.image.to_numpy() == idt).all() and (q.label.to_numpy() == np.asarray(S["test"]["clean"][1])).all()),
                 "train_test_id_overlap": len(set(map(str, np.asarray(Sr["ids"])[Sr["tr"]])) & set(map(str, np.asarray(Sr["ids"])[Sr["te"]]))),
                 "train_test_group_overlap": len(set(map(str, np.asarray(Sr["groups"])[Sr["tr"]])) & set(map(str, np.asarray(Sr["groups"])[Sr["te"]]))),
                 **flag_support(ds, S)}
            rep["splits"].append(r); print("preflight", {k: v for k, v in r.items() if k != "support_distinct_originals"}, flush=True)
    fh, PH, IVH, don = XR.hair_with_saved(); rep["a9"] = {"recipients": int(sum(int(i.sum()) for i in IVH["inside"])), "donors": int(len({d for f in don for d in f if d})), "rows": int(sum(len(f[0]) for f in fh))}
    n, d = 9705, 4096; rng = np.random.default_rng(0); y = np.tile((rng.random(n) < .2).astype(int), 3); o = np.tile(np.arange(n), 3); v = np.repeat([0, 1, 2], n)
    B = [rng.normal(size=(3 * n, 1024)) + 0.3 * y[:, None] for _ in range(4)]; tt = {}
    for mode in ("balanced", "X3"):
        t0 = time.time(); h = H.Head(1.0, 1.0, mode).fit(B, y, o, v); tt[mode] = {"s": round(time.time() - t0, 1), "converged": bool(h.converged), "iter": int(h.n_iter)}
    t0 = time.time(); X.PairHead(1.0, 1.0).fit(B, y, o, v); tt["T4-type PairHead"] = round(time.time() - t0, 1)
    rep["timing_bcn_size_synthetic"] = tt
    rep["ok"] = bool(all(r["status"] == "ok" and r["C"] > 0 and r["lambda"] > 0 and r["test_rows_equal_x2"] and r["iv_equal_x2"] and r["t4_saved_rows_equal"]
                         and r["train_test_id_overlap"] == 0 and r["train_test_group_overlap"] == 0 and r["view_codes"] == [0, 1, 2] for r in rep["splits"]))
    RES4.mkdir(parents=True, exist_ok=True); json.dump(rep, open(RES4 / "x3_preflight.json", "w"), indent=1, default=str)
    status(f"X3 preflight (no real-label fit): ok {rep['ok']}; synthetic BCN-size fits {tt}.")


# ------------------------------------------------------------------ registration
def registered():
    import subprocess
    rel = str(REG4.relative_to(R.ROOT)); c = subprocess.run(["git", "-C", str(R.ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "-C", str(R.ROOT), "fetch", "-q", "origin", R.BRANCH], capture_output=True)
    ok = bool(c) and subprocess.run(["git", "-C", str(R.ROOT), "merge-base", "--is-ancestor", c, f"origin/{R.BRANCH}"]).returncode == 0
    dirty = subprocess.run(["git", "-C", str(R.ROOT), "status", "--porcelain", "--", rel, str(HERE.relative_to(R.ROOT)), str(X2DIR.relative_to(R.ROOT))], capture_output=True, text=True).stdout.strip()
    if not ok or dirty: sys.exit(f"refused: X3 registration / code not committed and on the remote (commit {c or 'none'}, dirty {dirty!r})")
    reg = REG4.read_text()
    for f, h in {**code_hashes(), "x2_run.py": sha_file(X2DIR / "x2_run.py")}.items():
        if h not in reg: sys.exit(f"refused: {f} sha1 {h} is not the registered code")
    return sha_file(REG4)


# ------------------------------------------------------------------ score
def _margin(h, B):
    p = np.clip(h.predict_proba(B)[:, 1], 1e-300, 1 - 1e-16); return np.log(p) - np.log1p(-p)


def tilt_diag(h, Bt, y, pairs):
    m = _margin(h, Bt); sign = (1.0 - 2.0 * y[pairs[:, 0]])[:, None]; ce = np.logaddexp(0., sign * m[pairs]); q = np.exp(ce - logsumexp(ce, axis=1, keepdims=True))
    mx = q.max(1); return {"mean_largest_view_weight": float(mx.mean()), "frac_largest_weight_gt_0.40": float((mx > 0.40).mean())}


def restored(arr, a, B, lam):
    h = X.PairHead(float(arr[f"{a}|C"]), lam); h.W = arr[f"{a}|W"]; h.stats = [(arr[f"{a}|mu{j}"], arr[f"{a}|sd{j}"]) for j in range(int(arr[f"{a}|nblocks"]))]
    return h.predict_proba(B)[:, 1]


def score():
    gate("score", ("regen",)); reg = registered()
    with R.Lock(path=LOCK4):
        import data as Dt, stages as St
        Dt.cpu_leace(); CH = t4_choices(); ck = R.Checkpoints("x3", root=PRIV4 / "checkpoints"); fits, par = [], []
        mk = R.Marker(R.marker_key("x3_score", "all", "all", "X3", {"registration": reg}), root=PRIV4 / "markers")
        if mk.begin({"study": "x3"}) == "resume": print("resuming an interrupted X3 score (verified units reused)", flush=True)
        D = Dt.LOC["bcn"]()[0]; cfg, elig, dmap, F = XR.a9_inputs(); fa, Pa, _, _ = x1.load_P("a9_bcn")
        for ds in DS:
            raw, ss = sets(ds); sv = x1._saved8(ds); P, IV, folds, PH, IVH, FH = {}, {v: [] for v in POS}, [], {}, {v: [] for v in POS}, []
            for j, (Sr, S) in enumerate(zip(raw, ss)):
                c = CH[(ds, S["split"])]; idt = np.asarray(S["test"]["clean"][3]).astype(str)
                views = {(v, "reversed"): S["test"][v][0] for v in POS}; views[("clean", "clean")] = S["test"]["clean"][0]
                if ds == "bcn":
                    oh, pk, pn, fold, kid, _ = XR.hair_order(D, j, idt, elig); views.update({("H",) + k: b for k, b in XR.hair_views(S, oh, pk, pn, F).items()})
                def fn(S=S, c=c, views=views, idt=idt, j=j, ds=ds):
                    ref, tf, _ = St.fit8("T4", S, c["C"], c["lambda"]); mf = X.material_failure(ref)
                    if mf: raise RuntimeError(f"T4 refit failed: {mf}")
                    TB = {k: tf(b) for k, b in views.items()}; arr = {}; e = {}
                    for v in POS:                                                    # T4 parity vs the am. 17 private predictions, before any new head
                        q = sv[(sv.split == S["split"]) & (sv.arm == "T4") & (sv.position == v) & (sv.test == "reversed")]; assert (q.image.to_numpy() == idt).all()
                        e[f"{v}|reversed"] = float(np.abs(ref.predict_proba(TB[(v, "reversed")])[:, 1] - q.p1.to_numpy()).max())
                    q = sv[(sv.split == S["split"]) & (sv.arm == "T4") & (sv.position == "clean") & (sv.test == "clean")]; assert (q.image.to_numpy() == idt).all()
                    e["clean"] = float(np.abs(ref.predict_proba(TB[("clean", "clean")])[:, 1] - q.p1.to_numpy()).max())
                    if ds == "bcn":
                        for v in POS:
                            for t in ("hair", "neut", "disc"): e[f"A9 {v}|{t}"] = float(np.abs(ref.predict_proba(TB[("H", v, t)])[:, 1] - Pa[("T4", v, t)][j]).max())
                        e["A9 clean"] = float(np.abs(ref.predict_proba(TB[("H", "clean", "clean")])[:, 1] - Pa[("T4", "inside", "clean")][j]).max())
                    if max(e.values()) >= 1e-9: raise ArithmeticError(f"T4 parity failed {ds} {S['split']} {e}")
                    Bt, yt, orig, var, _ = S["trip"]; pairs = H.check_triplets(yt, orig, var); ix = pairs[:, 0]
                    heads = {a: H.fit_on_t4(S, tf, ref, c, a) for a in ("balanced", "X3")}
                    rec = {"t4_parity": e, "t4_converged": bool(ref.converged), "train_prevalence": float(yt[ix].mean()), "used_flags": list(map(int, ref.used))}
                    for a, h in (("T4", ref),) + tuple(heads.items()):
                        arr[f"{a}|W"] = h.W; arr[f"{a}|C"] = np.float64(h.C); arr[f"{a}|nblocks"] = np.int64(len(h.stats))
                        for b, (mu, sd) in enumerate(h.stats): arr[f"{a}|mu{b}"] = mu; arr[f"{a}|sd{b}"] = sd
                        if a != "T4": rec[a] = {"converged": bool(h.converged), "n_iter": int(h.n_iter), "message": str(getattr(h, "message", "")), **getattr(h, "_last", {})}
                    TBt = tf(Bt); rec["X3"].update(tilt_diag(heads["X3"], TBt, yt, pairs))
                    for key, B in TB.items():
                        k = "|".join(key); p = ref.predict_proba(B)[:, 1]; arr[f"T4|{k}"] = p; arr[f"T4-prior|{k}"] = H.training_prior_adjust(p, yt[ix])
                        for a, h in heads.items():
                            arr[f"{a}|{k}"] = h.predict_proba(B)[:, 1]
                            er = float(np.abs(restored(arr, a, B, c["lambda"]) - arr[f"{a}|{k}"]).max())
                            if er >= 1e-9: raise ArithmeticError(f"restored state parity {a} {k} {er}")
                    for k_, v_ in arr.items():
                        if not np.isfinite(v_).all(): raise ArithmeticError(f"nonfinite {k_}")
                    return arr, rec
                meta = {"registration": reg, "code": code_hashes(), "features": X.hash_arrays(S["trip"], {"|".join(k): b for k, b in views.items()}),
                        "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]), "config": {"C": c["C"], "lambda": c["lambda"], "arms": list(ARMS3)}}
                arr, rec = ck.run((ds, S["split"], "x3-arms"), meta, fn)
                par.append({"dataset": ds, "split": S["split"], **{f"t4_{k}": v for k, v in rec["t4_parity"].items()}})
                fits.append({"dataset": ds, "split": S["split"], **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in rec.items() if k != "t4_parity"}})
                for a in ARMS3:
                    for v in POS:
                        P.setdefault((a, v, "reversed"), []).append(arr[f"{a}|{v}|reversed"]); P.setdefault((a, v, "clean"), []).append(arr[f"{a}|clean|clean"])
                        if ds == "bcn":
                            for t in ("hair", "neut", "disc"): PH.setdefault((a, v, t), []).append(arr[f"{a}|H|{v}|{t}"])
                            PH.setdefault((a, v, "clean"), []).append(arr[f"{a}|H|clean|clean"])
                for v in POS: IV[v].append(S["test"][v][4])
                folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
                if ds == "bcn":
                    for v in POS: IVH[v].append(pk)
                    FH.append(fold)
                print("x3 unit", ds, S["split"], {a: rec[a]["converged"] for a in ("balanced", "X3")}, rec["X3"].get("mean_largest_view_weight"), flush=True)
            XR_save(f"disc_{ds}", folds, P, IV)
            if ds == "bcn": XR_save("hair_bcn", FH, PH, IVH)
        RES4.mkdir(parents=True, exist_ok=True); pd.DataFrame(par).to_csv(RES4 / "x3_parity.csv", index=False); pd.DataFrame(fits).to_csv(RES4 / "x3_fits.csv", index=False)
        out = build(); mk.finish({"verdict": out}); status(f"X3 scored (x): decision '{out}' (x3_family.csv, x3_verdict.json, x3_results.csv).")


def XR_save(name, folds, P, IV):
    arr = {}
    for j, (y, g) in enumerate(folds): arr[f"f{j}|y"] = np.asarray(y); g = np.asarray(g); arr[f"f{j}|g"] = g if g.dtype.kind in "iufb" else g.astype(str)
    keys = sorted(P, key=repr)
    for q, k in enumerate(keys):
        for j, p in enumerate(P[k]): arr[f"k{q}|f{j}"] = np.asarray(p, np.float64)
    for v, ms in IV.items():
        for j, m in enumerate(ms): arr[f"iv|{v}|f{j}"] = np.asarray(m, bool)
    PRIV4.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIV4 / f"preds_{name}.npz", **arr)
    json.dump({"n_folds": len(folds), "keys": [list(k) for k in keys], "iv": sorted(IV)}, open(PRIV4 / f"preds_{name}.json", "w"))


def XR_load(name):
    idx = json.load(open(PRIV4 / f"preds_{name}.json")); n = idx["n_folds"]
    with np.load(PRIV4 / f"preds_{name}.npz", allow_pickle=False) as z:
        return [(z[f"f{j}|y"], z[f"f{j}|g"]) for j in range(n)], {tuple(k): [z[f"k{q}|f{j}"] for j in range(n)] for q, k in enumerate(idx["keys"])}, {v: [z[f"iv|{v}|f{j}"] for j in range(n)] for v in idx["iv"]}


# ------------------------------------------------------------------ tables and decision (saved predictions only)
def populations():
    out = {}
    for ds in DS:
        fo, P, IV = XR_load(f"disc_{ds}"); f2, P2, IV2, _ = XR.load_P(f"disc_{ds}")
        assert all((fo[j][0] == f2[j][0]).all() and (np.asarray(fo[j][1]).astype(str) == np.asarray(f2[j][1]).astype(str)).all() and all((IV[v][j] == IV2[v][j]).all() for v in POS) for j in range(len(fo))), ("rows", ds)
        for k in [k for k in P if k[2] == "clean" and k[1] == "inside"]: assert all(np.array_equal(a, b) for a, b in zip(P[k], P[(k[0], "outside", "clean")])), ("clean copies differ", k)
        P = dict(P); P.update({k: v for k, v in P2.items() if k[0] in DESC + ("C2",)}); out[ds] = (fo, P, IV)
    fo, P, IV = XR_load("hair_bcn"); fh, PH2, IVH2, don = XR.hair_with_saved()
    assert all((fo[j][0] == fh[j][0]).all() and all((IV[v][j] == IVH2[v][j]).all() for v in POS) for j in range(len(fo))), "hair rows"
    P = dict(P); P.update({k: v for k, v in PH2.items() if k[0] in DESC + ("C2",)}); out["hair"] = (fo, P, IV, don)
    return out


def confusion_rows(ds, endpoint, folds, P, IV, test, arms):
    """Ordinary accuracy, confusion counts (strict > 0.5), false-positive / -negative changes and flips vs T4, pooled over splits; also per-split mean BACC."""
    rows = []; y = np.concatenate([f[0] for f in folds])
    for v in (POS if test != "clean" else ("inside",)):
        ref = np.concatenate(P[("T4", v, test)]) > 0.5 if ("T4", v, test) in P else None
        for a in arms:
            if (a, v, test) not in P: continue
            yh = np.concatenate(P[(a, v, test)]) > 0.5; tp = int((yh & (y == 1)).sum()); fn = int((~yh & (y == 1)).sum()); fp = int((yh & (y == 0)).sum()); tn = int((~yh & (y == 0)).sum())
            r = {"mark": "x", "study": "x3", "dataset": ds, "endpoint": endpoint, "kind": "confusion (pooled splits, > 0.5)", "arm": a, "position": v, "test": test, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                 "accuracy": (tp + tn) / len(y), "sensitivity_pooled": tp / max(tp + fn, 1), "specificity_pooled": tn / max(tn + fp, 1)}
            if ref is not None:
                r.update({"fp_minus_T4": fp - int((ref & (y == 0)).sum()), "fn_minus_T4": fn - int((~ref & (y == 1)).sum()), "flips_vs_T4": int((yh != ref).sum()),
                          "flips_0to1_vs_T4": int((yh & ~ref).sum()), "flips_1to0_vs_T4": int((~yh & ref).sum())})
            rows.append(r)
    return rows


def group_rows(base, folds, P, IV, test, arms):
    rows = []; y = np.concatenate([f[0] for f in folds])
    for a in arms:
        for v in POS:
            if (a, v, test) not in P: continue
            p = np.concatenate(P[(a, v, test)]); art = np.concatenate(IV[v]); cells = []
            for c in (0, 1):
                for g in (0, 1):
                    m = (y == c) & (art == bool(g)); n = int(m.sum()); cells.append({"label": c, "artifact": g, "n": n, "acc": float(((p[m] > 0.5) == c).mean()) if n else np.nan})
            sup = [x for x in cells if x["n"] >= XR.SUPPORT_MIN]; uns = [x for x in cells if x["n"] < XR.SUPPORT_MIN]; w = min(sup, key=lambda x: x["acc"]) if sup else None
            rows.append({"mark": "x", **base, "kind": "label x artifact groups", "arm": a, "position": v, "test": test, "groups": json.dumps(cells), "unsupported_cells": json.dumps(uns),
                         "worst_supported_acc": w["acc"] if w else np.nan, "worst_group": f"y{w['label']}|art{w['artifact']}" if w else None})
    return rows


def _split_bacc(folds, P, key, keep):
    vals = []
    for j, (y, _) in enumerate(folds):
        m = keep[j]; yy = y[m]; yh = P[key][j][m] > 0.5; vals.append(0.5 * ((yh[yy == 1]).mean() + (~yh[yy == 0]).mean()))
    return float(np.mean(vals))


def build():
    import data as Dt, stages as St                                                 # noqa: F401
    pop = populations(); E = {}
    for ds in DS: E[ds] = x1.Ev(pop[ds][0], pop[ds][1])
    E["hair"] = x1.Ev(pop["hair"][0], pop["hair"][1])
    ev = {"pad_disc": E["pad"], "pad_clean": E["pad"], "bcn_disc": E["bcn"], "bcn_clean": E["bcn"], "cbd_disc": E["cbd"], "cbd_clean": E["cbd"], "bcn_hair": E["hair"]}
    fam = [r for ep in EV3.ALL for r in EV3.paired(ev[ep], ep)]; out = EV3.decide(fam)
    rows = []; arms = ARMS3 + DESC + ("C2",)
    for key, ds, tests, t in (("pad", "pad", ("reversed", "clean"), "reversed"), ("bcn", "bcn", ("reversed", "clean"), "reversed"), ("cbd", "cbd", ("reversed", "clean"), "reversed"), ("hair", "bcn", ("hair", "neut", "disc", "clean"), "hair")):
        fo, P, IV = pop[key][:3]; ep = f"{ds}_{'hair' if key == 'hair' else 'disc'}"; base = {"study": "x3", "dataset": ds, "endpoint": ep}; Ek = E[key]
        Pm = {k: v for k, v in P.items() if k[0] in arms + ("A1", "A3", "A4", "A7")}
        rows += x1.counts(base, fo) + x1.metric_rows(base, Ek, fo, Pm, IV, tests)
        for b in ("T2", "presence", "C2"):                                             # descriptive: X3 and T4 vs T2 / X2-A / C2 (aligned rows)
            for a in ("X3", "T4"):
                for m in ("auroc", "bacc"):
                    if all((x, v, t) in P for x in (a, b) for v in POS): rows.append({**x1.contrast_row(base, Ek, a, b, "worst", t, m=m, label=f"{a} - {b} [{m}]"), "metric": m})
                    if t == "reversed" and all((x, "inside", "clean") in P for x in (a, b)): rows.append({**x1.contrast_row(base, Ek, a, b, "inside", "clean", m=m, label=f"{a} - {b} [{m}] (clean)"), "metric": m, "kind": "clean"})
        for a in ARMS3:
            for pos in POS + ("worst",):
                if all((a, v, tt) in P for v in POS for tt in (t, "clean")): rows.append({**x1._within(base, Ek, a, pos, t, "clean"), "kind": f"clean -> {t} change"})
                if key == "hair": rows.append({**x1._within(base, Ek, a, pos, "hair", "neut"), "kind": "neutral -> hair change"})
        for tt in tests: rows += confusion_rows(ds, ep, fo, P, IV, tt, arms)
        rows += group_rows(base, fo, P, IV, t, arms)
        if key == "hair":
            don = pop["hair"][3]
            for b in ("T4", "T4-prior", "balanced"):
                for m in ("auroc", "bacc"):
                    vals = []
                    for blk in range(10):
                        keep = [np.array([(d == "") or (int(x1.sha1(d), 16) % 10 != blk) for d in f]) for f in don]
                        sc = (lambda x: min(x1._split_auc(fo, P, (x, v, "hair"), keep) for v in POS)) if m == "auroc" else (lambda x: min(_split_bacc(fo, P, (x, v, "hair"), keep) for v in POS))
                        if m == "auroc" and b == "T4-prior": continue
                        vals.append(sc("X3") - sc(b))
                    if vals: rows.append({"mark": "x", **base, "kind": "donor-block leave-one-out", "contrast": f"X3 - {b}", "metric": m, "position": "worst", "test": "hair", "min": min(vals), "max": max(vals)})
            rows += [{**r_, "endpoint": "bcn_hair"} for r_ in x1.donor_cluster(base, fo, {k: v for k, v in P.items() if k[0] in ("X3", "T4")}, IV, don)]
    RES4.mkdir(parents=True, exist_ok=True); pd.DataFrame(fam).to_csv(RES4 / "x3_family.csv", index=False); pd.DataFrame(rows).to_csv(RES4 / "x3_results.csv", index=False)
    json.dump({"decision": out, "k": EV3.K, "primary": list(EV3.PRIMARY), "refs": list(EV3.REFS), "mark": "x"}, open(RES4 / "x3_verdict.json", "w"), indent=1)
    return out


def regen():
    global RES4
    keep = RES4; RES4 = PRIV4 / "regen"; RES4.mkdir(parents=True, exist_ok=True)
    with R.Lock(path=PRIV4 / "run_x3_regen.lock"): build()
    RES4 = keep; chk = []
    for t in ("x3_family.csv", "x3_results.csv"): chk.append({"table": t, **x1._cmp(pd.read_csv(PRIV4 / "regen" / t), pd.read_csv(RES4 / t))})
    a, b = json.load(open(PRIV4 / "regen" / "x3_verdict.json")), json.load(open(RES4 / "x3_verdict.json")); chk.append({"table": "x3_verdict.json", "same_shape": a == b, "max_abs_diff": 0.0 if a == b else np.nan, "text_mismatches": 0 if a == b else 1})
    d = pd.DataFrame(chk); d.insert(0, "checked_utc", time.strftime("%F %H:%M", time.gmtime())); d.to_csv(RES4 / "x3_regen_check.csv", index=False); print(d.to_string())
    status(f"X3 regeneration (no fit): {d[['table', 'same_shape', 'max_abs_diff', 'text_mismatches']].to_dict('records')}.")


if __name__ == "__main__":
    fn = {"preflight": preflight, "score": score, "regen": regen}.get(CMD)
    if fn is None: sys.exit(__doc__)
    fn()
