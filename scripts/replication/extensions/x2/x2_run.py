"""A73 exploratory X2 (docs/extensions/x2/REGISTRATION.md): balanced single-view augmentation (C2) with standard (presence) LEACE
(X2-A) and location-aware LEACE (X2-B).  Exploratory ("x"): reused evaluation data, no confirmatory claim.  CPU only, existing features.

    python x2_run.py preflight   # inventory, alignment, duplicate notes, synthetic timing at actual dimensions (no real-label fit)
    python x2_run.py parity      # after the registration is on the remote: C2 refit == saved P1B C2 (< 1e-9); A9 loader == saved T1
    python x2_run.py score       # once: three arms per split, all frozen views; tables
    python x2_run.py regen       # tables from the saved private predictions only; exact comparison

Fitting / prediction: x2.fit_split (adapter, unchanged).  Paired results and verdicts: evaluate.endpoint_rows / verdicts (unchanged).
Split loaders, C2 rows, checkpoints, bootstrap and A9 test builders: the X1 / am. 17 code, imported read-only.
"""
import os, sys, json, time, hashlib
from pathlib import Path
CMD = sys.argv[1] if len(sys.argv) > 1 else "help"; ARGS = sys.argv[2:]
HERE = Path(__file__).resolve().parent; X1DIR = HERE.parent / "x1_followup"; EXT = HERE.parent / "a7_a8_pad"
sys.path[:0] = [str(HERE), str(X1DIR), str(EXT)]
sys.argv = ["x1.py", f"x2_{CMD}"]                                                  # x1 / run.py read the stage name (CPU lane); nothing is launched
import x1                                                                          # noqa: E402  (read-only reuse; x1 starts no stage on import)
import numpy as np, pandas as pd                                                   # noqa: E402
import core as X, run as R                                                         # noqa: E402
import x2                                                                          # noqa: E402
import importlib.util as _ilu                                                      # noqa: E402
# Correction 1 (REGISTRATION.md, 2026-12-20): the adapter's evaluate.py is loaded under its own module name, never as "evaluate", so that
# p4.setup("pad") imports P27's evaluate module (the same isolation as data.p16_data).  The adapter file itself is unchanged.
_spec = _ilu.spec_from_file_location("x2_adapter_evaluate", HERE / "evaluate.py"); EV = _ilu.module_from_spec(_spec); _spec.loader.exec_module(EV)
sys.modules["x2_adapter_evaluate"] = EV
assert "evaluate" not in sys.modules, "the module name evaluate must stay free for P27"

PRIV2 = Path("/workspace/data/extensions/x2"); RES2 = R.ROOT / "results/extensions/x2"; DOC2 = R.ROOT / "docs/extensions/x2"
STATUS2 = DOC2 / "STATUS.md"; REG2 = DOC2 / "REGISTRATION.md"; LOCK2 = PRIV2 / "run_x2.lock"
POS = ("inside", "outside"); ARMS = EV.ARMS; SEED = 20261215; K = EV.K
EST_H = {"preflight": 0.3, "parity": 0.6, "score": 2.0, "regen": 0.5}               # hours, gate estimates (updated in the registration)
CORE_DS = ("pad", "bcn"); OPT_DS = ("ham", "cbd")                                  # OPT_DS only if the registration locks optional scope 2
SUPPORT_MIN = 20                                                                   # worst supported label x artifact group: >= 20 images


def status(msg):
    line = f"- {time.strftime('%F %H:%M', time.gmtime())} UTC — {msg}"; print(line, flush=True); DOC2.mkdir(parents=True, exist_ok=True)
    with open(STATUS2, "a") as f: f.write(line + "\n")


def gate(stage):
    """Cumulative spend + this stage + projected remaining X2 work + max(US$1, 15 %) <= US$25 (run.budget_ok)."""
    rest = {"preflight": ("parity", "score", "regen"), "parity": ("score", "regen"), "score": ("regen",), "regen": ()}[stage]
    ok, info = R.budget_ok(EST_H[stage], other_hours=sum(EST_H[s] for s in rest) + 0.3)   # + 0.3 h reporting
    print("gate", stage, ok, info, flush=True)
    if not ok: status(f"X2 {stage} DEFERRED by the budget gate {info}; progress preserved"); sys.exit(2)
    return info


def sha_file(p): return hashlib.sha1(Path(p).read_bytes()).hexdigest()


def code_hashes():
    return {f.name: sha_file(f) for f in sorted(HERE.glob("*.py"))}


def c2_choices():
    c = json.load(open(x1.RESX1 / "choices_p1b.json"))["choices"]
    return {(r["dataset"], r["split"]): r for r in c if r["arm"] == "C2"}


# ------------------------------------------------------------------ LEACE state (numeric, no pickles): the core.leace_dxd map, rebuilt exactly
def leace_state(z, y, flags, shrink=0.1):
    """The same computation as core.leace_dxd, returning (mu, L, Rm, singular values, rank) so the map is stored as numbers."""
    Xm = np.asarray(z, np.float64); A = np.asarray(flags, np.float64); y = np.asarray(y); Xr = Xm.copy(); Ar = A.copy()
    for c in np.unique(y): m = y == c; Xr[m] -= Xm[m].mean(0); Ar[m] -= A[m].mean(0)
    mu = Xm.mean(0); n, d = Xr.shape; S = Xr.T @ Xr / n; S = (1 - shrink) * S + shrink * np.trace(S) / d * np.eye(d)
    l, V = np.linalg.eigh(S); l = np.clip(l, 1e-12, None); Wh = (V / np.sqrt(l)) @ V.T; Wi = (V * np.sqrt(l)) @ V.T
    U, s, _ = np.linalg.svd(Wh @ (Xr.T @ Ar / n), full_matrices=False); keep = s > 1e-10 * max(s.max(), 1e-30); U = U[:, keep]
    return mu, Wh @ U, U.T @ Wi, s, int(keep.sum())


def fit_arm(blocks, y, orig, rows, C, mode):
    """x2.fit_split plus the fit record: support per class x view, effective rank, residual ratio, convergence, numeric state."""
    m = x2.fit_split(X, blocks, y, orig, rows, C=C, mode=mode); n = len(y); view = np.asarray(rows) // n; yy = np.asarray(y)
    rec = {"mode": mode, "C": float(C), "n_train": int(n), "support": {f"y{c}": np.bincount(view[yy == c], minlength=3).tolist() for c in (0, 1)},
           "residual_ratio": m.residual_ratio, "converged": bool(m.head.converged), "n_iter": int(m.head.n_iter), "message": m.head.message, "rank": 0}
    state = {f"{mode}|W": m.head.W}
    for j, (mu, sd) in enumerate(m.head.stats): state[f"{mode}|mu{j}"] = mu; state[f"{mode}|sd{j}"] = sd
    if mode != "C2":
        z = np.concatenate([np.asarray(b, np.float64) for b in blocks], 1); fl = x2.training_flags(yy, view, mode)
        mu, L, Rm, s, rank = leace_state(z, yy, fl); rec["rank"] = rank; rec["singular_values"] = [float(v) for v in s]
        mine = z - ((z - mu) @ L) @ Rm; rec["state_vs_adapter_max_abs"] = float(np.abs(mine - m.mapping(z)).max())
        state.update({f"{mode}|leace_mu": mu, f"{mode}|leace_L": L, f"{mode}|leace_R": Rm})
        want = {"presence": 1, "X2": 2}[mode]
        if rank != want: raise ArithmeticError(f"effective rank {rank} != {want} ({mode})")
        if rec["state_vs_adapter_max_abs"] > 1e-9: raise ArithmeticError("stored LEACE state != adapter map")
    return m, rec, state


# ------------------------------------------------------------------ private predictions (as x1.save_P / load_P, X2 folder)
def save_P(name, folds, P, IV=None, extra=None):
    arr = {}
    for j, (y, g) in enumerate(folds): arr[f"f{j}|y"] = np.asarray(y); g = np.asarray(g); arr[f"f{j}|g"] = g if g.dtype.kind in "iufb" else g.astype(str)
    keys = sorted(P, key=repr)
    for q, k in enumerate(keys):
        for j, p in enumerate(P[k]): arr[f"k{q}|f{j}"] = np.asarray(p, np.float64)
    for v, ms in (IV or {}).items():
        for j, m in enumerate(ms): arr[f"iv|{v}|f{j}"] = np.asarray(m, bool)
    PRIV2.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIV2 / f"preds_{name}.npz", **arr)
    json.dump({"n_folds": len(folds), "keys": [list(k) for k in keys], "iv": sorted(IV or {}), "extra": extra or {}}, open(PRIV2 / f"preds_{name}.json", "w"))


def load_P(name):
    idx = json.load(open(PRIV2 / f"preds_{name}.json")); n = idx["n_folds"]
    with np.load(PRIV2 / f"preds_{name}.npz", allow_pickle=False) as z:
        folds = [(z[f"f{j}|y"], z[f"f{j}|g"]) for j in range(n)]
        P = {tuple(k): [z[f"k{q}|f{j}"] for j in range(n)] for q, k in enumerate(idx["keys"])}
        IV = {v: [z[f"iv|{v}|f{j}"] for j in range(n)] for v in idx["iv"]}
    return folds, P, IV, idx["extra"]


# ------------------------------------------------------------------ data: P1B splits (disc) and the A9 hair builder (BCN)
def p1b_sets(ds):
    import stages as St
    raw = St.a8_raw_splits(ds); return raw, St.a8_sets(ds, raw)


def a9_inputs():
    """A9 hair / neutral W getters, eligible recipients and donor map exactly as x1.a9_score."""
    import p4
    cfg = p4.setup("bcn"); A = pd.read_csv(x1.PRIVX / "a9_assign.csv"); ok = A[A.donor.notna()]; elig = set(ok.recipient); dmap = dict(zip(ok.recipient, ok.donor))
    F = {(k, v): x1.TagFeats(cfg, f"x9_bcn_{k}_{v}") for k in x1.A9_KINDS for v in POS}
    return cfg, elig, dmap, F


def hair_order(D, s, ids8, elig):
    """x1.score_variants (T-heads): A8 test row index of every kept D['inside'] test row; kept = disc-absent rows + eligible recipients."""
    Sd = D["inside"][s]; ids = np.asarray(Sd["test_ids"]).astype(str); pres = np.asarray(Sd["pres_test"], bool); keep = ~pres | np.array([i in elig for i in ids])
    o = pd.Series(np.arange(len(ids8)), index=ids8).loc[ids[keep]].to_numpy(); pk = pres[keep]
    return o, pk, list(ids[keep][pk]), (np.asarray(Sd["y_test"])[keep], np.asarray(Sd["groups_test"])[keep]), ids[keep], int((~keep).sum())


def hair_views(S8, o, pk, pn, F):
    """{(position, test): blocks} on the A9 row order: registered reversed disc, transferred hair, neutral paste, clean."""
    import p4
    cl = [b[o] for b in S8["test"]["clean"][0]]; out = {("clean", "clean"): cl}
    for v in POS:
        out[(v, "disc")] = [b[o] for b in S8["test"][v][0]]
        for k in x1.A9_KINDS: out[(v, k)] = p4.variant_blocks(cl, pk, F[(k, v)].w(pn))
    return out


# ------------------------------------------------------------------ preflight (no real-label fit)
def preflight():
    gate("preflight")
    import data as Dt, stages as St
    Dt.cpu_leace(); rep = {"t": time.strftime("%F %H:%M UTC", time.gmtime()), "code_sha1": code_hashes(), "checks": {}, "inputs": {}}
    ch = rep["checks"]; C2 = c2_choices()
    import shutil, subprocess
    rep["machine"] = {"mem_available_gb": round(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30, 1), "disk_free_gb": round(shutil.disk_usage("/workspace").free / 2 ** 30, 1),
                      "cpu_threads_used": int(os.environ.get("OPENBLAS_NUM_THREADS", "0")), "nproc": os.cpu_count()}
    for f in ("choices_p1b.json", "a9_assignment.json"): rep["inputs"][f] = sha_file(x1.RESX1 / f)
    for f in ("preds_p1b_pad", "preds_p1b_bcn", "preds_a9_bcn", "preds_p1b_ham", "preds_p1b_cbd"):
        for e in ("npz", "json"): p = x1.PRIVX / f"{f}.{e}"; rep["inputs"][p.name] = sha_file(p) if p.exists() else "missing"
    rep["inputs"]["preds_a9_bcn_donors.npz"] = sha_file(x1.PRIVX / "preds_a9_bcn_donors.npz"); rep["inputs"]["a9_assign.csv"] = sha_file(x1.PRIVX / "a9_assign.csv")
    dims = {}
    for ds in CORE_DS + OPT_DS:
        raw, sets = p1b_sets(ds); fo, Ps, IVs, _ = x1.load_P(f"p1b_{ds}"); per = []
        for j, (Sr, S) in enumerate(zip(raw, sets)):
            c = C2[(ds, S["split"])]; ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); B, y, o, rows = x1.c_rows("C2", S, ids_tr); n = S["n_orig"]
            Bt, yt, ot, var, A = S["trip"]; view = rows // n; idt = np.asarray(S["test"]["clean"][3]).astype(str)
            te_ids = set(map(str, np.asarray(Sr["ids"])[Sr["te"]])); g_tr = set(map(str, np.asarray(Sr["groups"])[Sr["tr"]])); g_te = set(map(str, np.asarray(Sr["groups"])[Sr["te"]]))
            r = {"dataset": ds, "split": S["split"], "C2_status": c.get("status"), "C": c.get("C"), "n_orig": n,
                 "view_codes_ok": bool((var == np.repeat([0, 1, 2], n)).all() and (ot == np.tile(np.arange(n), 3)).all()),
                 "orig_in_order": bool((o == np.arange(n)).all() and ((rows % n) == o).all()),
                 "view_counts": np.bincount(view, minlength=3).tolist(), "view_counts_frozen": c.get("view_counts_clean_inside_outside"),
                 "class_view_ptp_max": int(max(np.ptp(np.bincount(view[y == k], minlength=3)) for k in (0, 1))),
                 "block_widths": [int(b.shape[1]) for b in B], "dtype": str(B[0].dtype),
                 "train_test_id_overlap": len(set(ids_tr) & te_ids), "train_test_group_overlap": len(g_tr & g_te),
                 "test_y_groups_match_p1b": bool((np.asarray(S["test"]["clean"][1]) == fo[j][0]).all() and (np.asarray(S["test"]["clean"][2]).astype(str) == np.asarray(fo[j][1]).astype(str)).all()),
                 "test_iv_match_p1b": bool(all((np.asarray(S["test"][v][4]) == IVs[v][j]).all() for v in POS)),
                 "saved_C2_keys": all(("C2", v, t) in Ps for v in POS for t in ("reversed", "clean")),
                 "n_test": int(len(idt)), "n_test_ids_unique": int(len(set(idt)))}
            r["ok"] = bool(r["C2_status"] == "ok" and r["view_codes_ok"] and r["orig_in_order"] and r["view_counts"] == r["view_counts_frozen"] and r["class_view_ptp_max"] <= 1
                           and r["train_test_id_overlap"] == 0 and r["train_test_group_overlap"] == 0 and r["test_y_groups_match_p1b"] and r["test_iv_match_p1b"] and r["saved_C2_keys"] and r["n_test"] == r["n_test_ids_unique"])
            per.append(r); dims[ds] = (n, r["block_widths"])
            print("pre", ds, S["split"], r["ok"], flush=True)
        ch[ds] = per
    # A9 hair inputs (BCN)
    D, _ = Dt.LOC["bcn"](); cfg, elig, dmap, F = a9_inputs(); fa, Pa, IVa, exa = x1.load_P("a9_bcn"); don = np.load(x1.PRIVX / "preds_a9_bcn_donors.npz")
    raw, sets = p1b_sets("bcn"); a9 = []
    for s, S8 in enumerate(sets):
        ids8 = np.asarray(S8["test"]["clean"][3]).astype(str); o, pk, pn, fold, kid, ex = hair_order(D, s, ids8, elig)
        a9.append({"split": S8["split"], "rows": int(len(o)), "recipients": int(pk.sum()), "excluded": ex,
                   "folds_match_saved_a9": bool((fold[0] == fa[s][0]).all() and (np.asarray(fold[1]).astype(str) == np.asarray(fa[s][1]).astype(str)).all()),
                   "iv_match_saved_a9": bool(all((pk == IVa[v][s]).all() for v in POS)),
                   "donors_match_saved": bool((np.array([dmap.get(i, "") for i in kid]) == don[f"f{s}"]).all()),
                   "unchanged_recipients_kept": int((~pk).sum()), "hair_rows_present": all(len(F[("hair", v)].w(pn)[0]) == len(pn) for v in POS),
                   "neutral_rows_present": all(len(F[("neut", v)].w(pn)[0]) == len(pn) for v in POS)})
    ch["a9"] = a9; ag = json.load(open(x1.RESX1 / "a9_assignment.json"))
    ch["a9_totals"] = {"assigned": int(len(dmap)), "donors": int(len(set(dmap.values()))), "frozen_assigned": ag["assigned"], "frozen_donors": ag["donors_eligible"],
                       "recipients_scored": int(sum(r["recipients"] for r in a9)), "ok": bool(len(dmap) == 4392 and len(set(dmap.values())) == 389 and all(r["folds_match_saved_a9"] and r["iv_match_saved_a9"] and r["donors_match_saved"] for r in a9))}
    ch["a9_authorization"] = "AMENDMENT_X1.md Addendum A (author-supplied Mendeley j5ywpd2p27 v2 donors, CC BY 4.0; disjoint-source donor audit a9_donor_audit.json)"
    # synthetic timing at actual dimensions (BCN, the largest core split): three arms + rank state
    n, w = dims["bcn"]; d = sum(w); rng = np.random.default_rng(0); z = rng.normal(size=(n, d)); yy = (rng.random(n) < 0.5).astype(int)
    v = np.zeros(n, int)
    for c in (0, 1): ix = np.where(yy == c)[0]; v[ix] = np.arange(len(ix)) % 3
    z[:, 0] += yy; z[:, 1] += 2 * (v != 0); z[:, 2] += (v == 1) * 1.0 - (v == 2); B = np.split(z, np.cumsum(w)[:-1], axis=1); rows = v * n + np.arange(n)
    tt = {}
    for mode in ARMS:
        t0 = time.time(); m, rec, _ = fit_arm(B, yy, np.arange(n), rows, 1.0, mode); tt[mode] = round(time.time() - t0, 1); print("timing", mode, tt[mode], rec["rank"], flush=True)
    rep["timing_s_per_split_bcn_synthetic"] = tt; rep["dims"] = {k: {"n_orig": a, "widths": b} for k, (a, b) in dims.items()}
    rep["checks_ok"] = bool(all(r["ok"] for ds in CORE_DS for r in ch[ds]) and ch["a9_totals"]["ok"])
    RES2.mkdir(parents=True, exist_ok=True); json.dump(rep, open(RES2 / "x2_preflight.json", "w"), indent=1, default=str)
    status(f"X2 preflight (no real-label fit): checks_ok {rep['checks_ok']}; synthetic BCN-size fit seconds {tt}; dims {rep['dims']}; machine {rep['machine']}.")


# ------------------------------------------------------------------ registration on the remote
def registered():
    """REGISTRATION.md committed, unmodified and on origin/<branch>; returns its sha1 (else exits)."""
    import subprocess
    rel = str(REG2.relative_to(R.ROOT)); c = subprocess.run(["git", "-C", str(R.ROOT), "log", "-1", "--format=%H", "--", rel], capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "-C", str(R.ROOT), "fetch", "-q", "origin", R.BRANCH], capture_output=True)
    ok = bool(c) and subprocess.run(["git", "-C", str(R.ROOT), "merge-base", "--is-ancestor", c, f"origin/{R.BRANCH}"]).returncode == 0
    dirty = subprocess.run(["git", "-C", str(R.ROOT), "status", "--porcelain", "--", rel, str(HERE.relative_to(R.ROOT))], capture_output=True, text=True).stdout.strip()
    if not ok or dirty: sys.exit(f"refused: X2 registration / code not committed and on the remote (commit {c or 'none'}, dirty {dirty!r})")
    reg = REG2.read_text(); hs = code_hashes()
    for f, h in hs.items():
        if h not in reg: sys.exit(f"refused: {f} sha1 {h} is not the registered code")
    return sha_file(REG2)


def opt_scope():
    """Optional scope locked in the registration (a line 'OPTIONAL SCOPE: <items>')."""
    for line in REG2.read_text().splitlines():
        if line.startswith("OPTIONAL SCOPE:"): return {x.strip() for x in line.split(":", 1)[1].split(",") if x.strip() and x.strip() != "none"}
    sys.exit("refused: registration has no OPTIONAL SCOPE line")


# ------------------------------------------------------------------ parity (after freeze, before any X2 score)
def parity():
    gate("parity"); reg = registered()
    with R.Lock(path=LOCK2):
        import data as Dt, stages as St
        Dt.cpu_leace(); C2 = c2_choices(); out = []
        mk = R.Marker(R.marker_key("x2_parity", "pad+bcn", "all", "C2+T1", {"registration": reg}), root=PRIV2 / "markers"); mk.begin({"study": "x2_parity"})
        for ds in CORE_DS:
            raw, sets = p1b_sets(ds); fo, Ps, _, _ = x1.load_P(f"p1b_{ds}")
            for j, (Sr, S) in enumerate(zip(raw, sets)):
                ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); B, y, o, rows = x1.c_rows("C2", S, ids_tr)
                m = x2.fit_split(X, B, y, o, rows, C=C2[(ds, S["split"])]["C"], mode="C2")
                err = max(float(np.abs(m.predict_proba(S["test"][v][0])[:, 1] - Ps[("C2", v, "reversed")][j]).max()) for v in POS)
                errc = float(np.abs(m.predict_proba(S["test"]["clean"][0])[:, 1] - Ps[("C2", "inside", "clean")][j]).max())
                out.append({"check": "C2 refit vs saved P1B C2", "dataset": ds, "split": S["split"], "reversed_max_abs": err, "clean_max_abs": errc, "ok": bool(max(err, errc) < 1e-9)})
                print("parity", out[-1], flush=True)
        D, _ = Dt.LOC["bcn"](); cfg, elig, dmap, F = a9_inputs(); fa, Pa, _, _ = x1.load_P("a9_bcn"); a8 = R.frozen("a8")
        C8 = {(c["split"], c["arm"]): c for c in a8["choices"] if c.get("dataset") == "bcn" and "arm" in c}; raw, sets = p1b_sets("bcn")
        for s, S8 in enumerate(sets):
            ids8 = np.asarray(S8["test"]["clean"][3]).astype(str); o, pk, pn, fold, _, _ = hair_order(D, s, ids8, elig); V = hair_views(S8, o, pk, pn, F)
            c = C8[(S8["split"], "T1")]; h, tf, _ = St.fit8("T1", S8, c["C"], c["lambda"])
            e = {f"{v}|{k}": float(np.abs(h.predict_proba(tf(V[(v, k)]))[:, 1] - Pa[("T1", v, k)][s]).max()) for v in POS for k in ("hair", "neut", "disc")}
            e["clean"] = float(np.abs(h.predict_proba(tf(V[("clean", "clean")]))[:, 1] - Pa[("T1", "inside", "clean")][s]).max())
            out.append({"check": "A9 loader: refit T1 on X2 hair views vs saved A9 T1", "dataset": "bcn", "split": S8["split"], **{f"{k}_max_abs": x for k, x in e.items()}, "ok": bool(max(e.values()) < 1e-9)})
            print("parity", out[-1], flush=True)
        ok = all(r["ok"] for r in out); pd.DataFrame(out).to_csv(RES2 / "x2_parity.csv", index=False); mk.finish({"ok": ok})
        status(f"X2 parity (registration sha1 {reg}): {'PASSED' if ok else 'FAILED'} — C2 refit vs saved P1B max |Δ| {max(max(r.get('reversed_max_abs', 0), r.get('clean_max_abs', 0)) for r in out if r['check'].startswith('C2')):.2e}; "
               f"A9 T1 loader max |Δ| {max(max(v for k, v in r.items() if k.endswith('_max_abs')) for r in out if r['check'].startswith('A9')):.2e} (x2_parity.csv).")
        if not ok: sys.exit("X2 stopped: parity failed")


# ------------------------------------------------------------------ score (once)
def score():
    gate("score"); reg = registered(); opt = opt_scope()
    if not (RES2 / "x2_parity.csv").exists() or not pd.read_csv(RES2 / "x2_parity.csv").ok.all(): sys.exit("refused: parity not passed")
    with R.Lock(path=LOCK2):
        import data as Dt, stages as St
        Dt.cpu_leace(); C2 = c2_choices(); ck = R.Checkpoints("x2", root=PRIV2 / "checkpoints"); fits = []
        mk = R.Marker(R.marker_key("x2_score", "all", "all", "all", {"registration": reg}), root=PRIV2 / "markers")
        if mk.begin({"study": "x2"}) == "resume": print("resuming an interrupted X2 score", flush=True)
        D = Dt.LOC["bcn"]()[0]; cfg, elig, dmap, F = a9_inputs()
        for ds in CORE_DS:
            raw, sets = p1b_sets(ds); fo, Ps, IVs, _ = x1.load_P(f"p1b_{ds}"); P, IV, folds = {}, {v: [] for v in POS}, []; PH, IVH, FH, DON = {}, {v: [] for v in POS}, [], []
            for j, (Sr, S) in enumerate(zip(raw, sets)):
                c = C2[(ds, S["split"])]; ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); B, y, o, rows = x1.c_rows("C2", S, ids_tr)
                views = {(v, "reversed"): S["test"][v][0] for v in POS}; views[("clean", "clean")] = S["test"]["clean"][0]
                if ds == "bcn":
                    ids8 = np.asarray(S["test"]["clean"][3]).astype(str); oh, pk, pn, fold, kid, _ = hair_order(D, j, ids8, elig)
                    views.update({("H",) + k: b for k, b in hair_views(S, oh, pk, pn, F).items()})
                def fn(B=B, y=y, o=o, rows=rows, c=c, views=views):
                    arr, info = {}, {}
                    for mode in ARMS:
                        m, rec, state = fit_arm(B, y, o, rows, c["C"], mode); info[mode] = rec; arr.update(state); arr[f"{mode}|rows"] = np.asarray(rows)
                        for key, tb in views.items(): arr[f"{mode}|" + "|".join(key)] = m.predict_proba(tb)[:, 1]
                    return arr, info
                meta = {"registration": reg, "code": code_hashes(), "features": X.hash_arrays(S["trip"], {"|".join(k): b for k, b in views.items()}),
                        "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]), "config": {"C": c["C"], "arms": list(ARMS)}}
                arr, info = ck.run((ds, S["split"], "all", "x2-arms"), meta, fn)
                for mode in ARMS:
                    fits.append({"dataset": ds, "split": S["split"], **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in info[mode].items()}})
                    for v in POS:
                        P[(mode, v, "reversed")] = P.get((mode, v, "reversed"), []) + [arr[f"{mode}|{v}|reversed"]]; P[(mode, v, "clean")] = P.get((mode, v, "clean"), []) + [arr[f"{mode}|clean|clean"]]
                c2err = max(float(np.abs(arr[f"C2|{v}|reversed"] - Ps[("C2", v, "reversed")][j]).max()) for v in POS)
                c2err = max(c2err, float(np.abs(arr["C2|clean|clean"] - Ps[("C2", "inside", "clean")][j]).max()))
                assert c2err < 1e-9, ("X2 C2 != saved P1B C2", ds, S["split"], c2err)
                for (a, v, t), ps in Ps.items():                                      # saved aligned comparators: C0, C1..C6 (T0..T4); C2 is X2's own
                    if a in ("C2", "C7"): continue
                    P.setdefault((x1.SAVED_C.get(a, a), v, t), []).append(ps[j])
                for v in POS: IV[v].append(S["test"][v][4])
                folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
                if ds == "bcn":
                    for mode in ARMS:
                        for v in POS:
                            for t in ("disc", "hair", "neut"): PH.setdefault((mode, v, t), []).append(arr[f"{mode}|H|{v}|{t}"])
                            PH.setdefault((mode, v, "clean"), []).append(arr[f"{mode}|H|clean|clean"])
                    for v in POS: IVH[v].append(pk)
                    FH.append(fold); DON.append(np.array([dmap.get(i, "") for i in kid]))
            P = {k: p for k, p in P.items() if len(p) == len(folds)}; save_P(f"disc_{ds}", folds, P, IV)
            if ds == "bcn": save_P("hair_bcn", FH, PH, IVH); np.savez_compressed(PRIV2 / "preds_hair_bcn_donors.npz", **{f"f{j}": d for j, d in enumerate(DON)})
        pd.DataFrame(fits).to_csv(RES2 / "x2_fits.csv", index=False)
        n = build_tables(); mk.finish({"study": "x2", "rows": n, "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X2 scored (x): {n} rows; units computed {len(ck.computed)}, reused {len(ck.reused)}; C2 inside every unit == saved P1B C2 (< 1e-9).")


# ------------------------------------------------------------------ tables (from saved private predictions only)
def hair_with_saved():
    """X2 hair predictions plus the saved, aligned A9 arms (A1, A3, A4, A7, T1-T4) on identical rows (checked)."""
    fh, PH, IVH, _ = load_P("hair_bcn"); fa, Pa, IVa, _ = x1.load_P("a9_bcn")
    for j in range(len(fh)):
        assert (fh[j][0] == fa[j][0]).all() and (np.asarray(fh[j][1]).astype(str) == np.asarray(fa[j][1]).astype(str)).all() and all((IVH[v][j] == IVa[v][j]).all() for v in POS), "hair rows != saved A9 rows"
    P = dict(PH)
    for k, ps in Pa.items():
        if k[0] not in ARMS and k not in P: P[k] = ps
    don = np.load(PRIV2 / "preds_hair_bcn_donors.npz"); return fh, P, IVH, [don[f"f{j}"] for j in range(len(fh))]


def disc_with_a4(ds):
    """X2 disc predictions plus the saved P1A A4 (registered reversed disc) reordered by image id onto the P1B rows, when available."""
    fo, P, IV, _ = load_P(f"disc_{ds}"); P = dict(P)
    try:
        import data as Dt, stages as St
        D = Dt.LOC[ds]()[0]; fa, Pa, _, _ = x1.load_P(f"p1a_{ds}"); sets = St.a8_sets(ds); A = {v: [] for v in POS}; C = []
        for s, S8 in enumerate(sets):
            ids8 = np.asarray(S8["test"]["clean"][3]).astype(str)
            for v in POS:
                idv = np.asarray(D[v][s]["test_ids"]).astype(str); q = pd.Series(np.arange(len(idv)), index=idv).loc[ids8].to_numpy(); A[v].append(np.asarray(Pa[("A4", v, "disc")][s])[q])
                if v == "inside": C.append(np.asarray(Pa[("A4", v, "clean")][s])[q])
            assert (np.asarray(D["inside"][s]["y_test"])[pd.Series(np.arange(len(ids8)), index=np.asarray(D["inside"][s]["test_ids"]).astype(str)).loc[ids8].to_numpy()] == fo[s][0]).all(), "A4 rows misaligned"
        for v in POS: P[("A4", v, "reversed")] = A[v]; P[("A4", v, "clean")] = C
    except (FileNotFoundError, KeyError) as e: print("A4 not aligned on", ds, repr(e))
    return fo, P, IV


def group_rows(base, folds, P, IV, test):
    """Accuracy at 0.5 per label x artifact group (artifact = disc / hair present on the row in that view), worst supported group (>= 20)."""
    rows = []; y = np.concatenate([f[0] for f in folds])
    for a in ARMS:
        for v in POS:
            if (a, v, test) not in P: continue
            p = np.concatenate(P[(a, v, test)]); art = np.concatenate(IV[v]); cells = []
            for c in (0, 1):
                for g in (0, 1):
                    m = (y == c) & (art == bool(g)); n = int(m.sum()); acc = float(((p[m] >= 0.5) == c).mean()) if n else np.nan
                    cells.append({"label": c, "artifact": g, "n": n, "acc": acc})
            sup = [x for x in cells if x["n"] >= SUPPORT_MIN]; w = min(sup, key=lambda x: x["acc"]) if sup else None
            rows.append({"mark": "x", **base, "kind": "label x artifact groups", "arm": a, "position": v, "test": test, "groups": json.dumps(cells), "undefined_or_unsupported": 4 - len(sup),
                         "worst_supported_acc": w["acc"] if w else np.nan, "worst_group": f"y{w['label']}|art{w['artifact']}" if w else None})
    return rows


DESC_REFS = ("C0", "T0", "T1", "T2", "T3", "T4", "A4")


def endpoint_tables(name, base, folds, P, IV, test, tests_all):
    E = x1.Ev(folds, P); rows = x1.counts(base, folds) + x1.metric_rows(base, E, folds, P, IV, tests_all)
    for a in ARMS:
        for r in DESC_REFS:
            if all((x, v, test) in P for x in (a, r) for v in POS): rows.append(x1.contrast_row(base, E, a, r, "worst", test, label=f"{a} - {r}"))
        for pos in POS + ("worst",):
            if all((a, v, t) in P for v in POS for t in (test, "clean")): rows.append({**x1._within(base, E, a, pos, test, "clean"), "kind": "clean -> test change"})
    rows += group_rows(base, folds, P, IV, test)
    return E, rows


def build_tables():
    import data as Dt, stages as St                                              # noqa: F401  (module paths: boot)
    rows, fam, ev, clean = [], [], {}, {}
    for ds in CORE_DS:
        fo, P, IV = disc_with_a4(ds); base = {"study": "x2", "dataset": ds, "endpoint": f"{ds}_disc"}
        E, r = endpoint_tables(f"{ds}_disc", base, fo, P, IV, "reversed", ("reversed", "clean")); rows += r; ev[f"{ds}_disc"] = E
        for a in ARMS: clean[(a, ds)] = E.pt((a, "inside", "clean"), "auroc") - E.pt(("C2", "inside", "clean"), "auroc")
        for a, b in (("presence", "C2"), ("X2", "presence"), ("X2", "C2")):
            rows.append({**x1.contrast_row(base, E, a, b, "inside", "clean", label=f"{a} - {b} (clean)"), "kind": "clean safeguard"})
    fh, PHs, IVH, don = hair_with_saved(); base = {"study": "x2", "dataset": "bcn", "endpoint": "bcn_hair"}
    E, r = endpoint_tables("bcn_hair", base, fh, PHs, IVH, "hair", ("hair", "neut", "disc", "clean")); rows += r; ev["bcn_hair"] = E
    for a in ARMS:
        for pos in POS + ("worst",): rows.append({**x1._within(base, E, a, pos, "hair", "neut"), "kind": "neutral -> hair change"})
    rows += [{**r_, "endpoint": "bcn_hair"} for r_ in x1.donor_cluster(base, fh, {k: v for k, v in PHs.items() if k[0] in ARMS}, IVH, don)]
    for exp, a, b in EV.CONTRASTS:                                                    # donor-block deletions (10 blocks, sha1(donor) mod 10), as A9
        vals = []
        for blk in range(10):
            keep = [np.array([(d == "") or (int(x1.sha1(d), 16) % 10 != blk) for d in f]) for f in don]
            w = lambda x: min(x1._split_auc(fh, PHs, (x, v, "hair"), keep) for v in POS); vals.append(w(a) - w(b))
        rows.append({"mark": "x", **base, "kind": "donor-block leave-one-out", "experiment": exp, "contrast": f"{a} - {b}", "position": "worst", "test": "hair", "min": min(vals), "max": max(vals)})
    for ep in EV.ENDPOINTS: fam += EV.endpoint_rows(X, ep, ev[ep])
    dec = EV.verdicts(fam, clean)
    pd.DataFrame(fam).to_csv(RES2 / "x2_family.csv", index=False); pd.DataFrame(rows).to_csv(RES2 / "x2_results.csv", index=False)
    json.dump({"verdicts": dec, "clean_delta": {f"{a}|{d}": v for (a, d), v in clean.items()}, "k": K, "mark": "x"}, open(RES2 / "x2_verdicts.json", "w"), indent=1)
    return len(fam) + len(rows)


def regen():
    """No fit: rebuild every X2 table from the saved private predictions into PRIV2/regen and compare with the committed tables."""
    global RES2
    keep = RES2; RES2 = PRIV2 / "regen"; RES2.mkdir(parents=True, exist_ok=True)
    with R.Lock(path=PRIV2 / "run_x2_regen.lock"): build_tables()
    RES2 = keep; chk = []
    for t in ("x2_family.csv", "x2_results.csv"):
        chk.append({"table": t, **x1._cmp(pd.read_csv(PRIV2 / "regen" / t), pd.read_csv(RES2 / t))})
    a, b = json.load(open(PRIV2 / "regen" / "x2_verdicts.json")), json.load(open(RES2 / "x2_verdicts.json")); chk.append({"table": "x2_verdicts.json", "same_shape": a == b, "max_abs_diff": 0.0 if a == b else np.nan, "text_mismatches": 0 if a == b else 1})
    d = pd.DataFrame(chk); d.insert(0, "checked_utc", time.strftime("%F %H:%M", time.gmtime())); d.to_csv(RES2 / "x2_regen_check.csv", index=False); print(d.to_string())
    status(f"X2 regeneration from saved predictions (no fit): {d[['table', 'same_shape', 'max_abs_diff', 'text_mismatches']].to_dict('records')}.")



# ------------------------------------------------------------------ optional scope (locked in the registration before any score; run after the core)
class Rebuilt:
    """A fitted arm rebuilt from its stored numeric state (head W, block statistics, LEACE mu / L / R): no refit."""
    def __init__(self, arr, mode, widths):
        self.h = X.PairHead(1.0); self.h.W = arr[f"{mode}|W"]; self.h.stats = [(arr[f"{mode}|mu{j}"], arr[f"{mode}|sd{j}"]) for j in range(len(widths))]
        self.widths = widths; self.lm = (arr[f"{mode}|leace_mu"], arr[f"{mode}|leace_L"], arr[f"{mode}|leace_R"]) if mode != "C2" else None
    def predict_proba(self, blocks):
        if self.lm is not None:
            z = np.concatenate([np.asarray(b, np.float64) for b in blocks], 1); mu, L, Rm = self.lm; z = z - ((z - mu) @ L) @ Rm
            blocks = np.split(z, np.cumsum(self.widths)[:-1], axis=1)
        return self.h.predict_proba(blocks)


def core_unit(ds, split):
    """Arrays of a completed core checkpoint unit (sha1-verified record), read-only."""
    ck = R.Checkpoints("x2", root=PRIV2 / "checkpoints"); a, j = ck._p((ds, split, "all", "x2-arms")); rec = json.load(open(j))
    assert sha_file(a) == rec["sha1"], ("core checkpoint corrupted", ds, split)
    with np.load(a, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def rebuilt_models(ds, split, S):
    arr = core_unit(ds, split); widths = [b.shape[1] for b in S["trip"][0]]; M = {m: Rebuilt(arr, m, widths) for m in ARMS}
    for m in ARMS:                                                                   # the rebuilt arm must reproduce its scored predictions exactly
        e = max(float(np.abs(M[m].predict_proba(S["test"][v][0])[:, 1] - arr[f"{m}|{v}|reversed"]).max()) for v in POS)
        assert e < 1e-12, ("rebuilt arm != scored arm", ds, split, m, e)
    return M


def opt_a11_square(ds, sets):
    """Item 1: A11 overlap levels (A11 eligible cohort, A9-style row order) and the P1A / P4 variants (square, neutral, no-change) on the
    D-order rows, for the three arms rebuilt from the core units; saved A11 / P1A arms are the original controls."""
    import data as Dt, p4
    D = Dt.LOC[ds]()[0]; cfg = p4.setup(ds); T = pd.read_csv(x1.PRIVX / "a11_place.csv"); E_ = T[(T.dataset == ds) & T.eligible]; elig = set(E_.image)
    p4r = R.PRIV / "p4"; ptag = cfg["tag"]; FL = {(k, t): x1.TagFeats(cfg, f"x11_{ds}_{k}_{t}") for k in ("disc", "neut") for t in x1.MID}
    NE = {v: x1.TagFeats(cfg, f"{ptag}_neutral_{v}", root=p4r, names_csv=p4r / f"{ptag}_names.csv") for v in POS}
    FV = {(var, v): p4.VarFeats(cfg, tag) for var, v, tag in p4.variant_tags(cfg)}
    A, IA, FA = {}, {v: [] for v in POS}, []; Q, IQ, FQ = {}, {v: [] for v in POS}, []
    for s, S8 in enumerate(sets):
        M = rebuilt_models(ds, S8["split"], S8); ids8 = np.asarray(S8["test"]["clean"][3]).astype(str)
        o, pk, pn, fold, _, _ = hair_order(D, s, ids8, elig); cl = [b[o] for b in S8["test"]["clean"][0]]
        lv = {f"L{t}": [b for b in p4.variant_blocks(cl, pk, FL[("disc", t)].w(pn))] for t in x1.MID}
        lv.update({f"N{t}": p4.variant_blocks(cl, pk, FL[("neut", t)].w(pn)) for t in x1.MID})
        lv["N0"] = p4.variant_blocks(cl, pk, NE["outside"].w(pn)); lv["N100"] = p4.variant_blocks(cl, pk, NE["inside"].w(pn))
        lv["L0"] = [b[o] for b in S8["test"]["outside"][0]]; lv["L100"] = [b[o] for b in S8["test"]["inside"][0]]; lv["clean"] = cl
        for m in ARMS:
            for lab, b in lv.items():
                p = M[m].predict_proba(b)[:, 1]
                for hv in POS: A.setdefault((m, hv, lab), []).append(p)
            for v in POS: A.setdefault((m, v, "disc"), []).append(A[(m, v, "L100" if v == "inside" else "L0")][-1])
        for v in POS: IA[v].append(pk)
        FA.append(fold)
        Sd = D["inside"][s]; idd = np.asarray(Sd["test_ids"]).astype(str); q = pd.Series(np.arange(len(ids8)), index=ids8).loc[idd].to_numpy(); pres = np.asarray(Sd["pres_test"], bool); pnq = list(idd[pres])
        clq = [b[q] for b in S8["test"]["clean"][0]]
        for m in ARMS:
            for v in POS:
                Q.setdefault((m, v, "disc"), []).append(M[m].predict_proba([b[q] for b in S8["test"][v][0]])[:, 1])
                for var in ("square", "neutral", "nochange"):
                    f = FV[(var, v if var != "nochange" else "any")]; Q.setdefault((m, v, var), []).append(M[m].predict_proba(p4.variant_blocks(clq, pres, f.w(pnq)))[:, 1])
                Q.setdefault((m, v, "clean"), []).append(M[m].predict_proba(clq)[:, 1])
        for v in POS: IQ[v].append(pres)
        FQ.append((np.asarray(Sd["y_test"]), np.asarray(Sd["groups_test"])))
    save_P(f"a11_{ds}", FA, A, IA); save_P(f"square_{ds}", FQ, Q, IQ)


def opt_disc(ds, raw, sets, cfun, saved, unit, ck, reg):
    """Items 2 / 3: the core disc loop (three arms fitted once per split, saved-C2 parity) for an extra dataset or a P6 cell."""
    fo, Ps, IVs, _ = saved; P, IV, folds, fits = {}, {v: [] for v in POS}, [], []
    for j, (Sr, S) in enumerate(zip(raw, sets)):
        c = cfun(S["split"]); ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); B, y, o, rows = x1.c_rows("C2", S, ids_tr)
        views = {(v, "reversed"): S["test"][v][0] for v in POS}; views[("clean", "clean")] = S["test"]["clean"][0]
        def fn(B=B, y=y, o=o, rows=rows, c=c, views=views):
            arr, info = {}, {}
            for mode in ARMS:
                m, rec, state = fit_arm(B, y, o, rows, c["C"], mode); info[mode] = rec; arr.update(state)
                for key, tb in views.items(): arr[f"{mode}|" + "|".join(key)] = m.predict_proba(tb)[:, 1]
            return arr, info
        meta = {"registration": reg, "code": code_hashes(), "features": X.hash_arrays(S["trip"], {"|".join(k): b for k, b in views.items()}),
                "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]), "config": {"C": c["C"], "arms": list(ARMS)}}
        arr, info = ck.run(unit + (S["split"], "x2-arms"), meta, fn)
        e = max([float(np.abs(arr[f"C2|{v}|reversed"] - Ps[("C2", v, "reversed")][j]).max()) for v in POS] + [float(np.abs(arr["C2|clean|clean"] - Ps[("C2", "inside", "clean")][j]).max())])
        if e >= 1e-9: raise AssertionError(f"C2 parity failed {unit} {S['split']} {e}")
        for mode in ARMS:
            fits.append({"unit": "|".join(unit), "split": S["split"], **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in info[mode].items()}})
            for v in POS: P.setdefault((mode, v, "reversed"), []).append(arr[f"{mode}|{v}|reversed"]); P.setdefault((mode, v, "clean"), []).append(arr[f"{mode}|clean|clean"])
        for (a, v, t), ps in Ps.items():
            if a in ("C2", "C7") or a in ARMS: continue
            P.setdefault((x1.SAVED_C.get(a, a), v, t), []).append(ps[j])
        for v in POS: IV[v].append(S["test"][v][4])
        folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
    P = {k: p for k, p in P.items() if len(p) == len(folds)}; return folds, P, IV, fits


def score_opt():
    """Locked optional scope, after the core: each item stops on its own failure (recorded), never touching the core results."""
    opt = opt_scope(); reg = registered()
    if not (PRIV2 / "preds_hair_bcn.json").exists(): sys.exit("refused: core not scored")
    ok, info = R.budget_ok(1.5, other_hours=0.6); print("gate opt", ok, info, flush=True)
    if not ok: status(f"X2 optional scope DEFERRED by the budget gate {info}"); sys.exit(2)
    with R.Lock(path=LOCK2):
        import data as Dt, stages as St
        Dt.cpu_leace(); ck = R.Checkpoints("x2_opt", root=PRIV2 / "checkpoints"); disp, fits = {}, []
        mk = R.Marker(R.marker_key("x2_opt", "all", "all", "all", {"registration": reg}), root=PRIV2 / "markers")
        if mk.begin({"study": "x2_opt"}) == "resume": print("resuming interrupted X2 optional scope", flush=True)
        if "a11_square" in opt:
            for ds in CORE_DS:
                try: opt_a11_square(ds, p1b_sets(ds)[1]); disp[f"a11_square_{ds}"] = "scored"
                except Exception as e: disp[f"a11_square_{ds}"] = f"stopped: {type(e).__name__}: {e}"[:300]
                print("opt", ds, disp[f"a11_square_{ds}"], flush=True)
        if "cbd" in opt:
            C2 = c2_choices()
            try:
                raw, sets = p1b_sets("cbd"); fo, P, IV, f = opt_disc("cbd", raw, sets, lambda sp: C2[("cbd", sp)], x1.load_P("p1b_cbd"), ("cbd",), ck, reg)
                save_P("disc_cbd", fo, P, IV); fits += f; disp["cbd"] = "scored"
            except Exception as e: disp["cbd"] = f"stopped: {type(e).__name__}: {e}"[:300]
            print("opt cbd", disp["cbd"], flush=True)
        if "p6" in opt:
            CH = json.load(open(x1.RESX1 / "choices_p6.json")); C6 = {(c["dataset"], c["encoder"], c["split"]): c for c in CH["choices"] if c["arm"] == "C2"}
            for ds, enc in [tuple(c) for c in CH["cells"]]:
                try:
                    F = x1.P6Feats(ds, enc); raw = x1.p6_raw(ds, F, "whole"); sets = x1.p6_sets(raw)
                    def cf(sp, ds=ds, enc=enc):
                        c = C6[(ds, enc, sp)]
                        if c.get("status") != "ok": raise ValueError(f"C2 choice not ok {ds} {enc} {sp}")
                        return c
                    fo, P, IV, f = opt_disc(ds, raw, sets, cf, x1.load_P(f"p6_{ds}_{enc}"), ("p6", ds, enc), ck, reg); save_P(f"p6_{ds}_{enc}", fo, P, IV); fits += f; disp[f"p6_{ds}_{enc}"] = "scored"
                except Exception as e: disp[f"p6_{ds}_{enc}"] = f"stopped: {type(e).__name__}: {e}"[:300]
                print("opt p6", ds, enc, disp[f"p6_{ds}_{enc}"], flush=True)
        for item in ("a11_square", "cbd", "p6"):
            if item not in opt: disp[item] = "not in the locked optional scope"
        disp["ham"] = "not run: no corrected (lesion-disjoint) HAM split with a frozen C2 choice exists (P1B HAM split shares 507 lesions between training and test); no new tuning is allowed"
        if fits: pd.DataFrame(fits).to_csv(RES2 / "x2_opt_fits.csv", index=False)
        json.dump(disp, open(RES2 / "x2_opt_dispositions.json", "w"), indent=1); n = build_opt_tables()
        mk.finish({"study": "x2_opt", "dispositions": disp, "rows": n})
        status(f"X2 optional scope (x, descriptive): {disp}; {n} rows (x2_optional.csv).")


def _three(base, E, test, pos="worst", k=1):
    return [{**x1.contrast_row(base, E, a, b, pos, test, k=k, label=f"{a} - {b}"), "experiment": exp} for exp, a, b in EV.CONTRASTS
            if all((x, v, test) in E.D for x in (a, b) for v in POS)]


def build_opt_tables(ds_list=CORE_DS, rest=True, disp=None, out="x2_optional.csv"):
    import data as Dt, stages as St                                              # noqa: F401
    rows = []
    if disp is None: disp = json.load(open(RES2 / "x2_opt_dispositions.json")) if (RES2 / "x2_opt_dispositions.json").exists() else {}
    for ds in ds_list:
        if disp.get(f"a11_square_{ds}") != "scored": continue
        fa, PA, IA, _ = load_P(f"a11_{ds}"); fs, Pa, Ia, _ = x1.load_P(f"a11_{ds}")
        assert all((fa[j][0] == fs[j][0]).all() and all((IA[v][j] == Ia[v][j]).all() for v in POS) for j in range(len(fa))), "A11 rows != saved A11 rows"
        P = {**{k: v for k, v in Pa.items() if k[0] not in ARMS}, **PA}; E = x1.Ev(fa, P); base = {"study": "x2_opt", "dataset": ds, "endpoint": f"{ds}_a11"}
        rows += x1.metric_rows(base, E, fa, P, IA, tuple(f"L{t}" for t in x1.LEVELS) + tuple(f"N{t}" for t in x1.LEVELS) + ("clean",))
        for a in ARMS:
            for r in ("C2",) + tuple(x for x in ARMS if x != a) + ("T1", "T2", "T4", "A1", "A4", "A7"):
                if r == a or not all((x, "inside", f"L{t}") in P for x in (a, r) for t in (0, 100)): continue
                da = E.d((a, "inside", "L0")) - E.d((a, "inside", "L100")); db = E.d((r, "inside", "L0")) - E.d((r, "inside", "L100")); iv = X.interval(da - db)
                pa = E.pt((a, "inside", "L0")) - E.pt((a, "inside", "L100")); pb = E.pt((r, "inside", "L0")) - E.pt((r, "inside", "L100"))
                rows.append({"mark": "x", **base, "family": "descriptive", "contrast": f"[AUROC(0) - AUROC(1)] {a} - {r} (inside-trained / shared heads)", "a": a, "b": r, "value": pa - pb,
                             "a_value": pa, "b_value": pb, "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"], "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]})
        fq, PQ, IQ, _ = load_P(f"square_{ds}"); fs, Ps, Is, _ = x1.load_P(f"p1a_{ds}")
        assert all((fq[j][0] == fs[j][0]).all() and all((IQ[v][j] == Is[v][j]).all() for v in POS) for j in range(len(fq))), "square rows != saved P1A rows"
        P = {**{k: v for k, v in Ps.items() if k[0] not in ARMS}, **PQ}; E = x1.Ev(fq, P); base = {"study": "x2_opt", "dataset": ds, "endpoint": f"{ds}_square"}
        rows += x1.metric_rows(base, E, fq, P, IQ, ("square", "neutral", "nochange", "disc", "clean"))
        for t in ("square", "neutral", "disc"):
            rows += _three(base, E, t)
            for a in ARMS:
                for r in ("T1", "T2", "T4", "A4"):
                    if all((x, v, t) in P for x in (a, r) for v in POS): rows.append(x1.contrast_row(base, E, a, r, "worst", t, label=f"{a} - {r}"))
    names = ([("cbd", "disc_cbd")] + [(f"p6_{k[3:]}", f"p6_{k[3:]}") for k in disp if k.startswith("p6_") and disp[k] == "scored"]) if rest else []
    for ep, nm in names:
        if not (PRIV2 / f"preds_{nm}.json").exists(): continue
        fo, P, IV, _ = load_P(nm); E = x1.Ev(fo, P); base = {"study": "x2_opt", "dataset": ep, "endpoint": f"{ep}_disc"}
        rows += x1.counts(base, fo) + x1.metric_rows(base, E, fo, P, IV, ("reversed", "clean")) + _three(base, E, "reversed")
        rows += [{**x1.contrast_row(base, E, a, b, "inside", "clean", label=f"{a} - {b} (clean)"), "kind": "clean safeguard", "experiment": exp} for exp, a, b in EV.CONTRASTS]
        for a in ARMS:
            for r in DESC_REFS:
                if all((x, v, "reversed") in P for x in (a, r) for v in POS): rows.append(x1.contrast_row(base, E, a, r, "worst", "reversed", label=f"{a} - {r}"))
    pd.DataFrame(rows).to_csv(RES2 / out, index=False); return len(rows)


def regen_opt():
    global RES2
    keep = RES2; RES2 = PRIV2 / "regen"; RES2.mkdir(parents=True, exist_ok=True)
    import shutil; shutil.copy(keep / "x2_opt_dispositions.json", RES2 / "x2_opt_dispositions.json")
    with R.Lock(path=PRIV2 / "run_x2_regen.lock"): build_opt_tables()
    RES2 = keep; c = {"checked_utc": time.strftime("%F %H:%M", time.gmtime()), "table": "x2_optional.csv", **x1._cmp(pd.read_csv(PRIV2 / "regen" / "x2_optional.csv"), pd.read_csv(RES2 / "x2_optional.csv"))}
    f = RES2 / "x2_regen_check.csv"; d = pd.read_csv(f) if f.exists() else pd.DataFrame(); d = pd.concat([d[d.table != "x2_optional.csv"] if len(d) else d, pd.DataFrame([c])]); d.to_csv(f, index=False)
    print(c); status(f"X2 optional regeneration (no fit): {c}.")



# ------------------------------------------------------------------ Correction 1: resume only the stopped PAD A11 / square optional item
PAD_OPT_OUT = "x2_optional_pad.csv"; PAD_OPT_DISP = "x2_opt_dispositions_pad.json"


def frozen_checks():
    """Before resuming: every committed X2 result file unchanged since its commit, the PAD core unit intact (record sha1), its stored
    numeric state rebuilding the scored predictions (< 1e-12), the saved PAD predictions equal to the unit's arrays, and the PAD item the
    only stopped one."""
    import subprocess
    files = sorted(RES2.glob("x2_*")); rec = {}
    for f in files:
        rel = str(f.relative_to(R.ROOT)); d = subprocess.run(["git", "-C", str(R.ROOT), "status", "--porcelain", "--", rel], capture_output=True, text=True).stdout.strip()
        if f.name not in (PAD_OPT_OUT, PAD_OPT_DISP, "x2_regen_check.csv", "x2_cbd_audit.csv"): assert not d, ("committed X2 result changed", rel, d)
        rec[f.name] = sha_file(f)
    disp = json.load(open(RES2 / "x2_opt_dispositions.json")); stopped = [k for k, v in disp.items() if str(v).startswith("stopped")]
    assert stopped == ["a11_square_pad"], ("unexpected stopped items", stopped)
    _, sets = p1b_sets("pad"); S8 = sets[0]; arr = core_unit("pad", S8["split"]); rebuilt_models("pad", S8["split"], S8)
    fo, P, _, _ = load_P("disc_pad")
    for m in ARMS:
        for v in POS: assert np.array_equal(P[(m, v, "reversed")][0], arr[f"{m}|{v}|reversed"]), ("saved PAD prediction != core unit", m, v)
        assert np.array_equal(P[(m, "inside", "clean")][0], arr[f"{m}|clean|clean"]), ("saved PAD clean != core unit", m)
    return {"result_sha1": rec, "pad_unit": "record sha1 ok; rebuilt arms == scored (< 1e-12); saved predictions == unit arrays (exact)"}


def score_opt_pad():
    reg = registered(); ok, info = R.budget_ok(0.4, other_hours=0.8); print("gate opt_pad", ok, info, flush=True)
    if not ok: status(f"X2 PAD optional item DEFERRED by the budget gate {info}"); sys.exit(2)
    with R.Lock(path=LOCK2):
        import data as Dt, stages as St
        Dt.cpu_leace(); chk = frozen_checks(); json.dump(chk, open(PRIV2 / "x2_opt_pad_frozen_checks.json", "w"), indent=1)
        status(f"X2 Correction 1 pre-checks passed: {chk['pad_unit']}; {len(chk['result_sha1'])} committed result files unchanged.")
        mk = R.Marker(R.marker_key("x2_opt_pad", "pad", "E5", "a11_square", {"registration": reg}), root=PRIV2 / "markers"); mk.begin({"study": "x2_opt_pad"})
        try: opt_a11_square("pad", p1b_sets("pad")[1]); d = {"a11_square_pad": "scored (after Correction 1)"}
        except Exception as e: d = {"a11_square_pad": f"stopped again: {type(e).__name__}: {e}"[:300]}
        json.dump(d, open(RES2 / PAD_OPT_DISP, "w"), indent=1)
        n = build_opt_tables(("pad",), rest=False, disp={"a11_square_pad": "scored"}, out=PAD_OPT_OUT) if d["a11_square_pad"].startswith("scored") else 0
        mk.finish({"disposition": d, "rows": n}); status(f"X2 PAD optional item (Correction 1; x, descriptive): {d}; {n} rows ({PAD_OPT_OUT}).")


def regen_opt_pad():
    global RES2
    keep = RES2; RES2 = PRIV2 / "regen"; RES2.mkdir(parents=True, exist_ok=True)
    with R.Lock(path=PRIV2 / "run_x2_regen.lock"): build_opt_tables(("pad",), rest=False, disp={"a11_square_pad": "scored"}, out=PAD_OPT_OUT)
    RES2 = keep; c = {"checked_utc": time.strftime("%F %H:%M", time.gmtime()), "table": PAD_OPT_OUT, **x1._cmp(pd.read_csv(PRIV2 / "regen" / PAD_OPT_OUT), pd.read_csv(RES2 / PAD_OPT_OUT))}
    f = RES2 / "x2_regen_check.csv"; d = pd.read_csv(f) if f.exists() else pd.DataFrame(); d = pd.concat([d[d.table != PAD_OPT_OUT] if len(d) else d, pd.DataFrame([c])]); d.to_csv(f, index=False)
    print(c); status(f"X2 PAD optional regeneration (no fit): {c}.")


if __name__ == "__main__":
    fn = {"preflight": preflight, "parity": parity, "score": score, "regen": regen, "score_opt": score_opt, "regen_opt": regen_opt,
          "score_opt_pad": score_opt_pad, "regen_opt_pad": regen_opt_pad}.get(CMD)
    if fn is None: sys.exit(__doc__)
    fn()
