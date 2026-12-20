"""A73 exploratory X2-C and conditional X2-D (docs/extensions/x2_final/REGISTRATION.md).  Exploratory ("x"), post-audit design on reused
data.  CPU only, existing caches.  X2-C: C2 rows, LEACE over [disc presence + eligible natural flags] estimated on the C2 rows.  X2-D (only
after a recorded X2-C verdict of exactly "failed"): the same flags, map estimated on all three cached training views, head on the C2 rows.

    python x2cd_run.py preflight    # inputs, alignment, flag eligibility, synthetic timing (no real-label fit)
    python x2cd_run.py parity       # after the registration is on the remote: X2-A / T2 / T4 / A9 references; PAD identity
    python x2cd_run.py score_c      # once: X2-C on CBDebug, BCN (+ hair); family k = 4; verdict
    python x2cd_run.py opt_c        # locked descriptive extras (BCN A11 / square from saved X2-C states; annotated BCN P6 cells)
    python x2cd_run.py score_d      # only if the committed X2-C verdict is exactly "failed"
    python x2cd_run.py regen        # every table and decision from saved predictions, exact comparison

Adapter (unchanged): last_arms.fit / restore, last_decision.summarize / verdict.  Helpers: the frozen X2 runner (x2_run.py, loaded by file
path under a unique module name with its corrected import isolation), X1 / am. 17 loaders, bootstrap and checkpoints (read-only reuse).
"""
import os, sys, json, time, hashlib
from pathlib import Path
import importlib.util as ilu
CMD = sys.argv[1] if len(sys.argv) > 1 else "help"
HERE = Path(__file__).resolve().parent; X2DIR = HERE.parent / "x2"


def _load(name, path):
    sp = ilu.spec_from_file_location(name, path); m = ilu.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m); return m


sys.argv = ["x2_run.py", f"x2cd_{CMD}"]
XR = _load("x2_run_frozen", X2DIR / "x2_run.py")                                     # sets the X1 / am. 17 paths; starts nothing
LA = _load("x2cd_last_arms", HERE / "last_arms.py"); LD = _load("x2cd_last_decision", HERE / "last_decision.py")
assert "evaluate" not in sys.modules
x1, X, R = XR.x1, XR.X, XR.R
import numpy as np, pandas as pd                                                    # noqa: E402

PRIV3 = Path("/workspace/data/extensions/x2_final"); RES3 = R.ROOT / "results/extensions/x2_final"; DOC3 = R.ROOT / "docs/extensions/x2_final"
STATUS3 = DOC3 / "STATUS.md"; REG3 = DOC3 / "REGISTRATION.md"; LOCK3 = PRIV3 / "run_x2cd.lock"; POS = XR.POS
EST_H = {"preflight": 0.2, "parity": 0.3, "score_c": 0.6, "opt_c": 0.5, "score_d": 0.6, "regen": 0.3}
MAIN_DS = ("cbd", "bcn"); REF_ARMS = ("presence", "C2", "X2", "C0", "T0", "T1", "T2", "T3", "T4")
P6_BCN = [("bcn", "dl"), ("bcn", "dfz"), ("bcn", "dino"), ("bcn", "r34")]; P6_PAD = [("pad", "dino"), ("pad", "r34"), ("pad", "dfz")]


def status(msg):
    line = f"- {time.strftime('%F %H:%M', time.gmtime())} UTC — {msg}"; print(line, flush=True); DOC3.mkdir(parents=True, exist_ok=True)
    with open(STATUS3, "a") as f: f.write(line + "\n")


def gate(stage, rest):
    ok, info = R.budget_ok(EST_H[stage], other_hours=sum(EST_H[s] for s in rest) + 0.3)
    print("gate", stage, ok, info, flush=True)
    if not ok: status(f"X2-C/D {stage} DEFERRED by the budget gate {info}; progress preserved"); sys.exit(2)


def sha_file(p): return hashlib.sha1(Path(p).read_bytes()).hexdigest()
def code_hashes(): return {f.name: sha_file(f) for f in sorted(HERE.glob("*.py"))}
def VF():
    import vf as VFm
    return VFm


def c2_choice(ds, split):
    if ds in ("pad", "bcn", "cbd"): return XR.c2_choices()[(ds, split)]
    raise KeyError(ds)


def save_P(name, folds, P, IV=None, extra=None):
    arr = {}
    for j, (y, g) in enumerate(folds): arr[f"f{j}|y"] = np.asarray(y); g = np.asarray(g); arr[f"f{j}|g"] = g if g.dtype.kind in "iufb" else g.astype(str)
    keys = sorted(P, key=repr)
    for q, k in enumerate(keys):
        for j, p in enumerate(P[k]): arr[f"k{q}|f{j}"] = np.asarray(p, np.float64)
    for v, ms in (IV or {}).items():
        for j, m in enumerate(ms): arr[f"iv|{v}|f{j}"] = np.asarray(m, bool)
    PRIV3.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIV3 / f"preds_{name}.npz", **arr)
    json.dump({"n_folds": len(folds), "keys": [list(k) for k in keys], "iv": sorted(IV or {}), "extra": extra or {}}, open(PRIV3 / f"preds_{name}.json", "w"))


def load_P(name, root=None):
    root = root or PRIV3; idx = json.load(open(root / f"preds_{name}.json")); n = idx["n_folds"]
    with np.load(root / f"preds_{name}.npz", allow_pickle=False) as z:
        folds = [(z[f"f{j}|y"], z[f"f{j}|g"]) for j in range(n)]
        P = {tuple(k): [z[f"k{q}|f{j}"] for j in range(n)] for q, k in enumerate(idx["keys"])}
        IV = {v: [z[f"iv|{v}|f{j}"] for j in range(n)] for v in idx["iv"]}
    return folds, P, IV, idx["extra"]


def x2a_unit(ds, split):
    """X2's saved unit for an X2-A reference split (core namespace for PAD / BCN, optional namespace for CBDebug), sha1-verified."""
    ns = "x2" if ds in ("pad", "bcn") else "x2_opt"; ck = R.Checkpoints(ns, root=XR.PRIV2 / "checkpoints")
    a, j = ck._p((ds, split, "all", "x2-arms") if ns == "x2" else (ds, split, "x2-arms")); rec = json.load(open(j)); assert sha_file(a) == rec["sha1"], ("X2 unit corrupted", ds, split)
    with np.load(a, allow_pickle=False) as z: return {k: z[k] for k in z.files}, rec["info"]


def flag_audit(ds, Sr, S):
    """Eligibility once on the C2 rows (original-level support, >= 3 with and without per class), names, supports, T2's set."""
    import data as Dt
    VFm = VF(); Bt, yt, orig, view, A = S["trip"]; n = S["n_orig"]; ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str)
    _, yh, _, rows = x1.c_rows("C2", S, ids_tr); Ar = A[rows]
    names = ["presence"] + (list(Dt.p16_data().ARTS) if ds == "cbd" else list(__import__("common").FLAGS) if ds == "bcn" else [])
    assert len(names) == A.shape[1], ("flag names", ds, len(names), A.shape)
    used = [int(j) for j in VFm.eligible(Ar, yh)]; t2 = [int(j) for j in VFm.eligible(A, yt)]
    sup = {names[j]: {f"y{c}_{w}": int(((Ar[:, j] == v) & (yh == c)).sum()) for c in (0, 1) for w, v in (("with", 1), ("without", 0))} for j in range(A.shape[1])}
    return {"dataset": ds, "split": S["split"], "flags": names, "eligible_c2_rows": [names[j] for j in used], "excluded": [nm for j, nm in enumerate(names) if j not in used],
            "t2_eligible_triplets": [names[j] for j in t2], "differs_from_t2": [names[j] for j in sorted(set(used) ^ set(t2))], "support_c2_rows": sup,
            "presence_is_col0": bool(np.array_equal(A[:, 0], view != 0)), "flags_constant_across_views": bool(np.array_equal(A[:, 1:], np.tile(A[:n, 1:], (3, 1)))),
            "identity_with_x2a": len(used) == 1}


# ------------------------------------------------------------------ preflight
def preflight():
    gate("preflight", ("parity", "score_c", "opt_c", "regen"))
    import data as Dt, shutil
    Dt.cpu_leace(); rep = {"t": time.strftime("%F %H:%M UTC", time.gmtime()), "code_sha1": code_hashes(), "x2_run_sha1": sha_file(X2DIR / "x2_run.py"), "flags": [], "align": []}
    rep["machine"] = {"mem_available_gb": round(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30, 1), "disk_free_gb": round(shutil.disk_usage("/workspace").free / 2 ** 30, 1)}
    for ds in ("cbd", "bcn", "pad"):
        raw, sets = XR.p1b_sets(ds); fo, P, IV, _ = XR.load_P(f"disc_{ds}")
        for j, (Sr, S) in enumerate(zip(raw, sets)):
            fa = flag_audit(ds, Sr, S); rep["flags"].append(fa); print("flags", ds, S["split"], fa["eligible_c2_rows"], fa["differs_from_t2"], flush=True)
            arr, _ = x2a_unit(ds, S["split"]); ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); _, yh, _, rows = x1.c_rows("C2", S, ids_tr)
            al = {"dataset": ds, "split": S["split"], "test_rows_equal_x2": bool((np.asarray(S["test"]["clean"][1]) == fo[j][0]).all() and (np.asarray(S["test"]["clean"][2]).astype(str) == np.asarray(fo[j][1]).astype(str)).all()),
                  "iv_equal_x2": bool(all((np.asarray(S["test"][v][4]) == IV[v][j]).all() for v in POS)),
                  "c2_rows_equal_x2a": bool(np.array_equal(rows, arr["presence|rows"])) if "presence|rows" in arr else "not stored (X2 optional unit); C2 rows re-derived by x1.c_rows (deterministic sha1 order) and checked against the frozen view counts",
                  "view_counts_equal_frozen": np.bincount(rows // S["n_orig"], minlength=3).tolist() == c2_choice(ds, S["split"])["view_counts_clean_inside_outside"],
                  "train_test_id_overlap": len(set(ids_tr) & set(map(str, np.asarray(Sr["ids"])[Sr["te"]]))),
                  "train_test_group_overlap": len(set(map(str, np.asarray(Sr["groups"])[Sr["tr"]])) & set(map(str, np.asarray(Sr["groups"])[Sr["te"]])))}
            rep["align"].append(al)
    import common as C
    df = C.load_df(); _, miss = C.flags(df); rep["bcn_flag_missingness"] = {"images": int(len(miss)), "missing_any_flag_set_to_0": int(miss.sum())}
    fh, PH, IVH, don = XR.hair_with_saved(); rep["a9"] = {"recipients": int(sum(int(i.sum()) for i in IVH["inside"])), "donors": int(len({d for f in don for d in f if d})), "rows": int(sum(len(f[0]) for f in fh))}
    n, d = 9705, 4096; rng = np.random.default_rng(0); z = rng.normal(size=(3 * n, d)); y = np.tile((rng.random(n) < .5).astype(int), 3); v = np.repeat([0, 1, 2], n)
    A = np.c_[(v != 0).astype(int), np.tile((rng.random((n, 3)) < .3).astype(int), (3, 1))]; S = {"trip": ([z[:, i * 1024:(i + 1) * 1024] for i in range(4)], y, np.tile(np.arange(n), 3), v, A), "n_orig": n}
    ids = np.array([f"s{i}" for i in range(n)]); tt = {}
    for mode in ("X2-C", "X2-D"):
        t0 = time.time(); LA.fit(X, XR.leace_state, x1.c_rows, VF().eligible, S, ids, 1.0, mode=mode, c_verdict="failed" if mode == "X2-D" else None); tt[mode] = round(time.time() - t0, 1)
    rep["timing_s_bcn_size_synthetic"] = tt
    rep["ok"] = bool(all(a["test_rows_equal_x2"] and a["iv_equal_x2"] and a["view_counts_equal_frozen"] and a["train_test_id_overlap"] == 0 and a["train_test_group_overlap"] == 0 and a["c2_rows_equal_x2a"] is not False for a in rep["align"])
                     and all(f["presence_is_col0"] and f["flags_constant_across_views"] for f in rep["flags"]))
    RES3.mkdir(parents=True, exist_ok=True); json.dump(rep, open(RES3 / "x2cd_preflight.json", "w"), indent=1, default=str)
    status(f"X2-C/D preflight (no real-label fit): ok {rep['ok']}; synthetic BCN-size fit seconds {tt}; BCN flag missingness {rep['bcn_flag_missingness']}.")


# ------------------------------------------------------------------ registration
def registered():
    import subprocess
    rel = str(REG3.relative_to(R.ROOT)); c = subprocess.run(["git", "-C", str(R.ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "-C", str(R.ROOT), "fetch", "-q", "origin", R.BRANCH], capture_output=True)
    ok = bool(c) and subprocess.run(["git", "-C", str(R.ROOT), "merge-base", "--is-ancestor", c, f"origin/{R.BRANCH}"]).returncode == 0
    dirty = subprocess.run(["git", "-C", str(R.ROOT), "status", "--porcelain", "--", rel, str(HERE.relative_to(R.ROOT)), str(X2DIR.relative_to(R.ROOT))], capture_output=True, text=True).stdout.strip()
    if not ok or dirty: sys.exit(f"refused: X2-C/D registration / code not committed and on the remote (commit {c or 'none'}, dirty {dirty!r})")
    reg = REG3.read_text()
    for f, h in {**code_hashes(), "x2_run.py": sha_file(X2DIR / "x2_run.py")}.items():
        if h not in reg: sys.exit(f"refused: {f} sha1 {h} is not the registered code")
    return sha_file(REG3)


def opt_scope():
    for line in REG3.read_text().splitlines():
        if line.startswith("OPTIONAL SCOPE:"): return {x.strip() for x in line.split(":", 1)[1].split(",") if x.strip() and x.strip() != "none"}
    sys.exit("refused: no OPTIONAL SCOPE line")


# ------------------------------------------------------------------ parity (after freeze, before any X2-C score)
def parity():
    gate("parity", ("score_c", "opt_c", "regen")); reg = registered()
    with R.Lock(path=LOCK3):
        import data as Dt
        Dt.cpu_leace(); out = []
        mk = R.Marker(R.marker_key("x2cd_parity", "all", "all", "refs", {"registration": reg}), root=PRIV3 / "markers"); mk.begin({"study": "x2cd_parity"})
        for ds in ("pad", "bcn", "cbd"):
            raw, sets = XR.p1b_sets(ds); fo, P, _, _ = XR.load_P(f"disc_{ds}"); sv = x1._saved8(ds)
            for j, (Sr, S) in enumerate(zip(raw, sets)):
                arr, _ = x2a_unit(ds, S["split"]); widths = [b.shape[1] for b in S["trip"][0]]; M = XR.Rebuilt(arr, "presence", widths)
                e = max(float(np.abs(M.predict_proba(S["test"][v][0])[:, 1] - P[("presence", v, "reversed")][j]).max()) for v in POS)
                e = max(e, float(np.abs(M.predict_proba(S["test"]["clean"][0])[:, 1] - P[("presence", "inside", "clean")][j]).max()))
                idt = np.asarray(S["test"]["clean"][3]).astype(str); et = 0.0
                for t in ("T2", "T4"):
                    for v in POS:                                               # am. 17 file layout: reversed rows per position; clean rows once (position "clean")
                        for tt in ("reversed", "clean"):
                            q = sv[(sv.split == S["split"]) & (sv.arm == t) & (sv.position == (v if tt == "reversed" else "clean")) & (sv.test == tt)]
                            assert len(q) == len(idt) and (q.image.to_numpy() == idt).all(), ("A8 order", ds, t, v, tt)
                            et = max(et, float(np.abs(q.p1.to_numpy() - P[(t, v, tt)][j]).max()))
                r = {"check": "X2-A rebuilt vs saved; saved T2 / T4 vs am. 17 A8 predictions", "dataset": ds, "split": S["split"], "x2a_max_abs": e, "t2_t4_max_abs": et}
                if ds == "pad":                                                         # identity: no natural flag -> X2-C == X2-A
                    m = LA.fit(X, XR.leace_state, x1.c_rows, VF().eligible, S, np.asarray(Sr["ids"])[Sr["tr"]].astype(str), c2_choice(ds, S["split"])["C"], mode="X2-C")
                    r["pad_identity_flags"] = m.record["flags"]; r["pad_identity_max_abs"] = max(float(np.abs(m.predict_proba(S["test"][v][0])[:, 1] - P[("presence", v, "reversed")][j]).max()) for v in POS)
                r["ok"] = bool(e < 1e-9 and et < 1e-9 and r.get("pad_identity_max_abs", 0.0) < 1e-9); out.append(r); print("parity", r, flush=True)
        fh, PH, IVH, _ = XR.hair_with_saved(); fa, Pa, _, _ = x1.load_P("a9_bcn")
        ea = max(float(np.abs(PH[(t, v, "hair")][j] - Pa[(t, v, "hair")][j]).max()) for t in ("T2", "T4") for v in POS for j in range(len(fh)))
        out.append({"check": "A9 T2 / T4 hair rows == saved A9 (rows checked in hair_with_saved)", "dataset": "bcn", "split": "all", "t2_t4_max_abs": ea, "ok": bool(ea < 1e-9)})
        ok = all(r["ok"] for r in out); RES3.mkdir(parents=True, exist_ok=True); pd.DataFrame(out).to_csv(RES3 / "x2cd_parity.csv", index=False); mk.finish({"ok": ok})
        status(f"X2-C/D parity (registration sha1 {reg}): {'PASSED' if ok else 'FAILED'} (x2cd_parity.csv).")
        if not ok: sys.exit("stopped: parity failed")


# ------------------------------------------------------------------ fit once per split, score every frozen view
def fit_unit(mode, ds, Sr, S, views, ck, reg, unit, C, c_verdict=None):
    ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str)
    def fn():
        m = LA.fit(X, XR.leace_state, x1.c_rows, VF().eligible, S, ids_tr, C, mode=mode, c_verdict=c_verdict); st = m.state(); rb = LA.restore(X, st)
        arr = {f"state|{k}": np.asarray(v) for k, v in st.items()}; rec = dict(m.record); e = 0.0
        for key, tb in views.items():
            p = m.predict_proba(tb)[:, 1]; arr["|".join(key)] = p; e = max(e, float(np.abs(rb.predict_proba(tb)[:, 1] - p).max()))
        rec["restored_state_max_abs"] = e
        if e >= 1e-9: raise ArithmeticError(f"restored state parity {e}")
        return arr, rec
    meta = {"registration": reg, "code": code_hashes(), "features": X.hash_arrays(S["trip"], {"|".join(k): b for k, b in views.items()}),
            "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]), "config": {"C": C, "mode": mode, "c_verdict": c_verdict}}
    return ck.run(unit, meta, fn)


def score_arm(mode, reg, c_verdict=None):
    import data as Dt
    Dt.cpu_leace(); ck = R.Checkpoints(f"x2cd_{mode}", root=PRIV3 / "checkpoints"); fits = []
    D = Dt.LOC["bcn"]()[0]; cfg, elig, dmap, F = XR.a9_inputs()
    for ds in MAIN_DS:
        raw, sets = XR.p1b_sets(ds); P, IV, folds, PH, IVH, FH = {}, {v: [] for v in POS}, [], {}, {v: [] for v in POS}, []
        for j, (Sr, S) in enumerate(zip(raw, sets)):
            views = {(v, "reversed"): S["test"][v][0] for v in POS}; views[("clean", "clean")] = S["test"]["clean"][0]
            if ds == "bcn":
                ids8 = np.asarray(S["test"]["clean"][3]).astype(str); oh, pk, pn, fold, kid, _ = XR.hair_order(D, j, ids8, elig)
                views.update({("H",) + k: b for k, b in XR.hair_views(S, oh, pk, pn, F).items()})
            arr, rec = fit_unit(mode, ds, Sr, S, views, ck, reg, (ds, S["split"], mode), c2_choice(ds, S["split"])["C"], c_verdict)
            fits.append({"dataset": ds, "split": S["split"], **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in rec.items()}})
            for v in POS: P.setdefault((mode, v, "reversed"), []).append(arr[f"{v}|reversed"]); P.setdefault((mode, v, "clean"), []).append(arr["clean|clean"]); IV[v].append(S["test"][v][4])
            folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
            if ds == "bcn":
                for v in POS:
                    for t in ("disc", "hair", "neut"): PH.setdefault((mode, v, t), []).append(arr[f"H|{v}|{t}"])
                    PH.setdefault((mode, v, "clean"), []).append(arr["H|clean|clean"]); IVH[v].append(pk)
                FH.append(fold)
            print("fit", mode, ds, S["split"], rec["flags"], rec["rank"], rec["converged"], flush=True)
        save_P(f"{mode}_disc_{ds}", folds, P, IV)
        if ds == "bcn": save_P(f"{mode}_hair_bcn", FH, PH, IVH)
    pd.DataFrame(fits).to_csv(RES3 / f"x2cd_fits_{mode}.csv", index=False)


# ------------------------------------------------------------------ tables and decisions (saved predictions only)
def evaluators(modes):
    """One Ev per endpoint data set (shared draws): CBDebug disc / clean, BCN disc / clean, BCN hair; aligned saved references."""
    E, PP = {}, {}
    for ds in MAIN_DS:
        fo, P, IV, _ = XR.load_P(f"disc_{ds}"); P = dict(P)
        for m in modes:
            f3, P3, _, _ = load_P(f"{m}_disc_{ds}")
            assert all((f3[j][0] == fo[j][0]).all() and (np.asarray(f3[j][1]).astype(str) == np.asarray(fo[j][1]).astype(str)).all() for j in range(len(fo))), ("rows differ", ds, m)
            P.update(P3)
        for k in [k for k in P if k[2] == "clean" and k[1] == "inside"]:
            assert all(np.array_equal(a, b) for a, b in zip(P[k], P[(k[0], "outside", "clean")])), ("clean copies differ", k)
        PP[ds] = (fo, P, IV); E[ds] = x1.Ev(fo, P)
    fh, PH, IVH, don = XR.hair_with_saved(); PH = dict(PH)
    for m in modes:
        f3, P3, _, _ = load_P(f"{m}_hair_bcn"); assert all((f3[j][0] == fh[j][0]).all() for j in range(len(fh))), "hair rows differ"; PH.update(P3)
    PP["hair"] = (fh, PH, IVH, don); E["hair"] = x1.Ev(fh, PH)
    return {"cbd_clean": E["cbd"], "cbd_disc": E["cbd"], "bcn_clean": E["bcn"], "bcn_disc": E["bcn"], "bcn_hair": E["hair"]}, PP


def group_rows(base, folds, P, IV, test, arms):
    rows = []; y = np.concatenate([f[0] for f in folds])
    for a in arms:
        for v in POS:
            if (a, v, test) not in P: continue
            p = np.concatenate(P[(a, v, test)]); art = np.concatenate(IV[v]); cells = []
            for c in (0, 1):
                for g in (0, 1):
                    m = (y == c) & (art == bool(g)); n = int(m.sum()); cells.append({"label": c, "artifact": g, "n": n, "acc": float(((p[m] >= 0.5) == c).mean()) if n else np.nan})
            sup = [x for x in cells if x["n"] >= XR.SUPPORT_MIN]; w = min(sup, key=lambda x: x["acc"]) if sup else None
            rows.append({"mark": "x", **base, "kind": "label x artifact groups", "arm": a, "position": v, "test": test, "groups": json.dumps(cells), "undefined_or_unsupported": 4 - len(sup),
                         "worst_supported_acc": w["acc"] if w else np.nan, "worst_group": f"y{w['label']}|art{w['artifact']}" if w else None})
    return rows


def cbd_diagnostics(folds, P, arms):
    """CBDebug within-artifact-count strata AUROC and Spearman correlation with the artifact count (diagnostics only)."""
    import data as Dt, ablate
    from sklearn.metrics import roc_auc_score
    D16 = Dt.p16_data(); ARTS = list(D16.ARTS); _, sets = XR.p1b_sets("cbd"); rows = []
    for j, S in enumerate(sets):
        te = pd.read_csv(ablate.CBD / f"split{j + 1}_test.csv"); te["iid"] = [D16.image_id(x) for x in te.image]
        T = te.set_index("iid").loc[np.asarray(S["test"]["clean"][3]).astype(str)]; y = folds[j][0]; na = (T[ARTS].to_numpy() > 0.5).sum(1)
        for a in arms:
            p = P[(a, "inside", "clean")][j]; st = [(int((na == c).sum()), roc_auc_score(y[na == c], p[na == c])) for c in np.unique(na) if (na == c).sum() >= 20 and 0 < y[na == c].mean() < 1]
            rows.append({"mark": "x", "dataset": "cbd", "kind": "CBDebug artifact-count diagnostic", "split": S["split"], "arm": a,
                         "within_stratum_auroc": float(np.average([s for _, s in st], weights=[n for n, _ in st])) if st else np.nan, "spearman_vs_artifact_count": float(pd.Series(p).corr(pd.Series(na), method="spearman"))})
    return rows


def build(modes, tag):
    import data as Dt, stages as St                                                 # noqa: F401
    E, PP = evaluators(modes); fam, rows, dec = [], [], {}
    for m in modes:
        r = [row for ep in LD.ENDPOINTS for row in LD.summarize(X, E[ep], ep, m)]; fam += r; dec[m] = LD.verdict(r, m)
    arms = list(modes) + [a for a in REF_ARMS]
    for ds, key, tests in (("cbd", "cbd", ("reversed", "clean")), ("bcn", "bcn", ("reversed", "clean")), ("bcn", "hair", ("hair", "neut", "disc", "clean"))):
        fo, P, IV = PP[key][:3]; base = {"study": "x2cd", "dataset": ds, "endpoint": f"{ds}_{'hair' if key == 'hair' else 'disc'}"}; Ek = E["bcn_hair" if key == "hair" else f"{ds}_disc"]
        Pm = {k: v for k, v in P.items() if k[0] in arms or k[0] in ("A1", "A3", "A4", "A7")}
        rows += x1.counts(base, fo) + x1.metric_rows(base, Ek, fo, Pm, IV, tests)
        t = "hair" if key == "hair" else "reversed"
        for a in modes:
            for b in [x for x in arms if x != a] + ["A4"]:
                if all((x, v, t) in P for x in (a, b) for v in POS): rows.append(x1.contrast_row(base, Ek, a, b, "worst", t, label=f"{a} - {b}"))
                if t == "reversed" and all((x, "inside", "clean") in P for x in (a, b)): rows.append({**x1.contrast_row(base, Ek, a, b, "inside", "clean", label=f"{a} - {b} (clean)"), "kind": "clean"})
            for pos in POS + ("worst",):
                if all((a, v, tt) in P for v in POS for tt in (t, "clean")): rows.append({**x1._within(base, Ek, a, pos, t, "clean"), "kind": "clean -> test change"})
        rows += group_rows(base, fo, P, IV, t, arms)
        if key == "hair":
            don = PP["hair"][3]; fh, PH = fo, P
            for a in modes:
                for b in ("presence",) + tuple(x for x in modes if x != a):
                    vals = []
                    for blk in range(10):
                        keep = [np.array([(d == "") or (int(x1.sha1(d), 16) % 10 != blk) for d in f]) for f in don]
                        w = lambda x: min(x1._split_auc(fh, PH, (x, v, "hair"), keep) for v in POS); vals.append(w(a) - w(b))
                    rows.append({"mark": "x", **base, "kind": "donor-block leave-one-out", "contrast": f"{a} - {b}", "position": "worst", "test": "hair", "min": min(vals), "max": max(vals)})
                rows += [{**r_, "endpoint": "bcn_hair"} for r_ in x1.donor_cluster(base, fh, {k: v for k, v in PH.items() if k[0] in (a, "presence")}, IV, don) if r_["arm"] == a]
        if ds == "cbd": rows += cbd_diagnostics(fo, P, [a for a in arms if (a, "inside", "clean") in P])
    pd.DataFrame(fam).to_csv(RES3 / f"x2cd_family_{tag}.csv", index=False); pd.DataFrame(rows).to_csv(RES3 / f"x2cd_results_{tag}.csv", index=False)
    json.dump({"verdicts": dec, "k": LD.K, "mark": "x"}, open(RES3 / f"x2cd_verdict_{tag}.json", "w"), indent=1)
    return dec


def score_c():
    gate("score_c", ("opt_c", "regen")); reg = registered()
    if not (RES3 / "x2cd_parity.csv").exists() or not pd.read_csv(RES3 / "x2cd_parity.csv").ok.all(): sys.exit("refused: parity not passed")
    with R.Lock(path=LOCK3):
        mk = R.Marker(R.marker_key("x2cd_score_c", "all", "all", "X2-C", {"registration": reg}), root=PRIV3 / "markers")
        if mk.begin({"study": "x2cd_c"}) == "resume": print("resuming interrupted X2-C score", flush=True)
        score_arm("X2-C", reg); dec = build(("X2-C",), "c"); mk.finish({"verdict": dec}); status(f"X2-C scored (x): verdict {dec['X2-C']} (x2cd_family_c.csv, x2cd_verdict_c.json).")


# ------------------------------------------------------------------ locked optional extras (descriptive)
def opt_c():
    reg = registered(); opt = opt_scope(); gate("opt_c", ("regen",))
    if not (RES3 / "x2cd_verdict_c.json").exists(): sys.exit("refused: X2-C not scored")
    with R.Lock(path=LOCK3):
        import data as Dt, p4
        Dt.cpu_leace(); disp = {}; ck = R.Checkpoints("x2cd_opt", root=PRIV3 / "checkpoints")
        mk = R.Marker(R.marker_key("x2cd_opt_c", "all", "all", "X2-C", {"registration": reg}), root=PRIV3 / "markers")
        if mk.begin({"study": "x2cd_opt_c"}) == "resume": print("resuming", flush=True)
        if "bcn_a11_square" in opt:
            try: _opt_a11_square_c(); disp["bcn_a11_square"] = "scored"
            except Exception as e: disp["bcn_a11_square"] = f"stopped: {type(e).__name__}: {e}"[:300]
        if "p6_bcn" in opt:
            CH = json.load(open(x1.RESX1 / "choices_p6.json")); C6 = {(c["dataset"], c["encoder"], c["split"]): c for c in CH["choices"] if c["arm"] == "C2"}
            for ds, enc in P6_BCN + P6_PAD:
                try:
                    F = x1.P6Feats(ds, enc); raw = x1.p6_raw(ds, F, "whole"); sets = x1.p6_sets(raw); fo, P0, _, _ = XR.load_P(f"p6_{ds}_{enc}"); P, IV, folds = {}, {v: [] for v in POS}, []
                    for j, (Sr, S) in enumerate(zip(raw, sets)):
                        c = C6[(ds, enc, S["split"])]; assert c.get("status") == "ok"
                        views = {(v, "reversed"): S["test"][v][0] for v in POS}; views[("clean", "clean")] = S["test"]["clean"][0]
                        arr, rec = fit_unit("X2-C", ds, Sr, S, views, ck, reg, ("p6", ds, enc, S["split"]), c["C"])
                        for v in POS: P.setdefault(("X2-C", v, "reversed"), []).append(arr[f"{v}|reversed"]); P.setdefault(("X2-C", v, "clean"), []).append(arr["clean|clean"]); IV[v].append(S["test"][v][4])
                        folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
                        if ds == "pad":                                                 # identity check against the saved X2-A P6 rows
                            e = max(float(np.abs(arr[f"{v}|reversed"] - P0[("presence", v, "reversed")][j]).max()) for v in POS); assert rec["identity_A"] and e < 1e-9, ("PAD P6 identity", enc, e)
                    save_P(f"X2-C_p6_{ds}_{enc}", folds, P, IV); disp[f"p6_{ds}_{enc}"] = "scored" if ds == "bcn" else "identity with X2-A verified (reused; no independent win)"
                except Exception as e: disp[f"p6_{ds}_{enc}"] = f"stopped: {type(e).__name__}: {e}"[:300]
                print("opt", ds, enc, disp[f"p6_{ds}_{enc}"], flush=True)
        json.dump(disp, open(RES3 / "x2cd_opt_dispositions.json", "w"), indent=1); n = build_opt(disp); mk.finish({"dispositions": disp, "rows": n})
        status(f"X2-C optional extras (x, descriptive): {disp}; {n} rows (x2cd_optional.csv).")


def _opt_a11_square_c():
    """BCN A11 levels and P4 variants for X2-C restored from its saved states (no refit), on the X2 rows; X2 / A11 / P1A arms as controls."""
    import data as Dt, p4
    ds = "bcn"; D = Dt.LOC[ds]()[0]; cfg = p4.setup(ds); T = pd.read_csv(x1.PRIVX / "a11_place.csv"); elig = set(T[(T.dataset == ds) & T.eligible].image)
    p4r = R.PRIV / "p4"; ptag = cfg["tag"]; FL = {(k, t): x1.TagFeats(cfg, f"x11_{ds}_{k}_{t}") for k in ("disc", "neut") for t in x1.MID}
    NE = {v: x1.TagFeats(cfg, f"{ptag}_neutral_{v}", root=p4r, names_csv=p4r / f"{ptag}_names.csv") for v in POS}; FV = {(var, v): p4.VarFeats(cfg, tag) for var, v, tag in p4.variant_tags(cfg)}
    _, sets = XR.p1b_sets(ds); ck = R.Checkpoints("x2cd_X2-C", root=PRIV3 / "checkpoints"); A, Q = {}, {}
    for s, S8 in enumerate(sets):
        a, j = ck._p((ds, S8["split"], "X2-C")); rec = json.load(open(j)); assert sha_file(a) == rec["sha1"]
        with np.load(a, allow_pickle=False) as z: st = {k[6:]: z[k] for k in z.files if k.startswith("state|")}; sc = {k: z[k] for k in z.files if not k.startswith("state|")}
        M = LA.restore(X, st); assert max(float(np.abs(M.predict_proba(S8["test"][v][0])[:, 1] - sc[f"{v}|reversed"]).max()) for v in POS) < 1e-12, "restored X2-C != scored"
        ids8 = np.asarray(S8["test"]["clean"][3]).astype(str); o, pk, pn, fold, _, _ = XR.hair_order(D, s, ids8, elig); cl = [b[o] for b in S8["test"]["clean"][0]]
        lv = {f"L{t}": p4.variant_blocks(cl, pk, FL[("disc", t)].w(pn)) for t in x1.MID}; lv.update({f"N{t}": p4.variant_blocks(cl, pk, FL[("neut", t)].w(pn)) for t in x1.MID})
        lv["N0"] = p4.variant_blocks(cl, pk, NE["outside"].w(pn)); lv["N100"] = p4.variant_blocks(cl, pk, NE["inside"].w(pn))
        lv["L0"] = [b[o] for b in S8["test"]["outside"][0]]; lv["L100"] = [b[o] for b in S8["test"]["inside"][0]]; lv["clean"] = cl
        for lab, b in lv.items():
            p = M.predict_proba(b)[:, 1]
            for hv in POS: A.setdefault(("X2-C", hv, lab), []).append(p)
        Sd = D["inside"][s]; idd = np.asarray(Sd["test_ids"]).astype(str); q = pd.Series(np.arange(len(ids8)), index=ids8).loc[idd].to_numpy(); pres = np.asarray(Sd["pres_test"], bool); pnq = list(idd[pres])
        clq = [b[q] for b in S8["test"]["clean"][0]]
        for v in POS:
            Q.setdefault(("X2-C", v, "disc"), []).append(M.predict_proba([b[q] for b in S8["test"][v][0]])[:, 1])
            for var in ("square", "neutral", "nochange"):
                f = FV[(var, v if var != "nochange" else "any")]; Q.setdefault(("X2-C", v, var), []).append(M.predict_proba(p4.variant_blocks(clq, pres, f.w(pnq)))[:, 1])
            Q.setdefault(("X2-C", v, "clean"), []).append(M.predict_proba(clq)[:, 1])
    fa, PA, IA, _ = XR.load_P("a11_bcn"); fq, PQ, IQ, _ = XR.load_P("square_bcn")
    save_P("X2-C_a11_bcn", fa, A, IA); save_P("X2-C_square_bcn", fq, Q, IQ)


def build_opt(disp):
    import data as Dt, stages as St                                                 # noqa: F401
    rows = []; ref = ("presence", "C2", "T1", "T2", "T4")
    if disp.get("bcn_a11_square") == "scored":
        for nm, tests, keyset in (("a11_bcn", tuple(f"L{t}" for t in x1.LEVELS) + tuple(f"N{t}" for t in x1.LEVELS) + ("clean",), "a11"), ("square_bcn", ("square", "neutral", "nochange", "disc", "clean"), "p1a")):
            fo, P2, IV, _ = XR.load_P(nm); _, P3, _, _ = load_P(f"X2-C_{nm}"); fs, Ps, _, _ = x1.load_P(f"{keyset}_bcn")
            P = {**{k: v for k, v in Ps.items() if k[0] not in P2}, **P2, **P3}; E = x1.Ev(fo, P); base = {"study": "x2cd_opt", "dataset": "bcn", "endpoint": f"bcn_{nm.split('_')[0]}"}
            rows += x1.metric_rows(base, E, fo, {k: v for k, v in P.items() if k[0] in ("X2-C",) + ref + ("A1", "A4")}, IV, tests)
            for t in (("L0",) if keyset == "a11" else ("square", "neutral", "disc")):
                for b in ref + ("A4",):
                    if all((x, v, t) in P for x in ("X2-C", b) for v in POS): rows.append(x1.contrast_row(base, E, "X2-C", b, "worst", t, label=f"X2-C - {b}"))
            if keyset == "a11":
                for b in ref + ("A1", "A4", "A7"):
                    if not all((x, "inside", f"L{t}") in P for x in ("X2-C", b) for t in (0, 100)): continue
                    da = E.d(("X2-C", "inside", "L0")) - E.d(("X2-C", "inside", "L100")); db = E.d((b, "inside", "L0")) - E.d((b, "inside", "L100")); iv = X.interval(da - db)
                    pa = E.pt(("X2-C", "inside", "L0")) - E.pt(("X2-C", "inside", "L100")); pb = E.pt((b, "inside", "L0")) - E.pt((b, "inside", "L100"))
                    rows.append({"mark": "x", **base, "family": "descriptive", "contrast": f"[AUROC(0) - AUROC(1)] X2-C - {b}", "value": pa - pb, "lo95": iv["lo95"], "hi95": iv["hi95"], "n_usable": iv["n_usable"]})
    for ds, enc in P6_BCN + P6_PAD:
        if not str(disp.get(f"p6_{ds}_{enc}", "")).startswith(("scored", "identity")): continue
        fo, P2, IV, _ = XR.load_P(f"p6_{ds}_{enc}"); f3, P3, _, _ = load_P(f"X2-C_p6_{ds}_{enc}")
        assert all((f3[j][0] == fo[j][0]).all() for j in range(len(fo))); P = {**P2, **P3}; E = x1.Ev(fo, P); base = {"study": "x2cd_opt", "dataset": ds, "endpoint": f"p6_{ds}_{enc}", "identity_with_x2a": ds == "pad"}
        rows += x1.counts(base, fo) + x1.metric_rows(base, E, fo, {k: v for k, v in P.items() if k[0] in ("X2-C",) + ref + ("C0", "T0", "T3")}, IV, ("reversed", "clean"))
        for b in ref + ("C0", "T0", "T3"):
            if all((x, v, "reversed") in P for x in ("X2-C", b) for v in POS):
                rows.append(x1.contrast_row(base, E, "X2-C", b, "worst", "reversed", label=f"X2-C - {b}")); rows.append({**x1.contrast_row(base, E, "X2-C", b, "inside", "clean", label=f"X2-C - {b} (clean)"), "kind": "clean"})
    pd.DataFrame(rows).to_csv(RES3 / "x2cd_optional.csv", index=False); return len(rows)


# ------------------------------------------------------------------ conditional X2-D
def score_d():
    reg = registered(); import subprocess
    f = RES3 / "x2cd_verdict_c.json"; rel = str(f.relative_to(R.ROOT))
    c = subprocess.run(["git", "-C", str(R.ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True, text=True).stdout.strip()
    on = bool(c) and subprocess.run(["git", "-C", str(R.ROOT), "merge-base", "--is-ancestor", c, f"origin/{R.BRANCH}"]).returncode == 0
    dirty = subprocess.run(["git", "-C", str(R.ROOT), "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip()
    if not on or dirty: sys.exit("refused: the X2-C verdict is not committed on the remote")
    recorded = json.load(open(f))["verdicts"]["X2-C"]
    if recorded != "failed": status(f"X2-D not run: the recorded X2-C verdict is '{recorded}' (only 'failed' triggers X2-D)."); return
    gate("score_d", ("regen",))
    with R.Lock(path=LOCK3):
        mk = R.Marker(R.marker_key("x2cd_score_d", "all", "all", "X2-D", {"registration": reg, "c_verdict": recorded}), root=PRIV3 / "markers")
        if mk.begin({"study": "x2cd_d"}) == "resume": print("resuming", flush=True)
        score_arm("X2-D", reg, c_verdict=recorded); dec = build(("X2-C", "X2-D"), "cd"); mk.finish({"verdict": dec}); status(f"X2-D scored (x): verdicts {dec} (x2cd_family_cd.csv, x2cd_verdict_cd.json).")


def regen():
    global RES3
    keep = RES3; RES3 = PRIV3 / "regen"; RES3.mkdir(parents=True, exist_ok=True); tags = [("c", ("X2-C",))] + ([("cd", ("X2-C", "X2-D"))] if (keep / "x2cd_verdict_cd.json").exists() else [])
    import shutil
    with R.Lock(path=PRIV3 / "run_x2cd_regen.lock"):
        for tag, modes in tags: build(modes, tag)
        if (keep / "x2cd_opt_dispositions.json").exists(): shutil.copy(keep / "x2cd_opt_dispositions.json", RES3 / "x2cd_opt_dispositions.json"); build_opt(json.load(open(keep / "x2cd_opt_dispositions.json")))
    RES3 = keep; chk = []
    for tag, _ in tags:
        for t in (f"x2cd_family_{tag}.csv", f"x2cd_results_{tag}.csv"): chk.append({"table": t, **x1._cmp(pd.read_csv(PRIV3 / "regen" / t), pd.read_csv(RES3 / t))})
        a, b = json.load(open(PRIV3 / "regen" / f"x2cd_verdict_{tag}.json")), json.load(open(RES3 / f"x2cd_verdict_{tag}.json")); chk.append({"table": f"x2cd_verdict_{tag}.json", "same_shape": a == b, "max_abs_diff": 0.0 if a == b else np.nan, "text_mismatches": 0 if a == b else 1})
    if (RES3 / "x2cd_optional.csv").exists(): chk.append({"table": "x2cd_optional.csv", **x1._cmp(pd.read_csv(PRIV3 / "regen" / "x2cd_optional.csv"), pd.read_csv(RES3 / "x2cd_optional.csv"))})
    d = pd.DataFrame(chk); d.insert(0, "checked_utc", time.strftime("%F %H:%M", time.gmtime())); d.to_csv(RES3 / "x2cd_regen_check.csv", index=False); print(d.to_string())
    status(f"X2-C/D regeneration (no fit): {d[['table', 'same_shape', 'max_abs_diff', 'text_mismatches']].to_dict('records')}.")


if __name__ == "__main__":
    fn = {"preflight": preflight, "parity": parity, "score_c": score_c, "opt_c": opt_c, "score_d": score_d, "regen": regen}.get(CMD)
    if fn is None: sys.exit(__doc__)
    fn()
