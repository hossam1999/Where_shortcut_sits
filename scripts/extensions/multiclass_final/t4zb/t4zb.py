"""T4-Z (binary): the manuscript's T4 (A8 arm T4, frozen per-split C and lambda, no new selection) with the PanDerm-L ring-zoom view of the
lesion appended as two extra blocks (CLS, mean; armv7.ring_zoom crop of the clean-image lesion mask, D4 mean), on every row and render T4 uses.
Registration T4ZB-20261220-v1.  Existing T4 / probe / CBDebug predictions are read from disk, never refitted.
    extract     (GPU) ring features for the 772 x 2 PAD padx renders (the only missing renders)
    score       (CPU) one T4-Z fit per dataset split with T4's frozen setting; reversed / clean / hair predictions (private)
    tables      (CPU) Tables 1-4 values from saved predictions (A8 FoldBoot draws), T4 and references from disk
"""
import os, sys, json, time, hashlib
from pathlib import Path
import importlib.util as ilu
CMD = sys.argv[1] if len(sys.argv) > 1 else "help"
if CMD != "extract":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "2")
ROOT = Path("<WORKSPACE>/wt_ext"); EXT = ROOT / "scripts/replication/extensions"
OUT = Path("<WORKSPACE>/data/extensions/t4zb_v1"); REC = Path("<WORKSPACE>/data/extensions/t4zb_v1_record"); RING = OUT / "ring"
REG = "T4ZB-20261220-v1"; CAP, RATE, T0 = 28.0, 0.1865, 1797341493; END = 1797829200          # 2026-12-21 05:00 UTC
FE = Path("<WORKSPACE>/data/v7l_p1"); V8 = Path("<WORKSPACE>/data/v8/feats"); X1V8 = Path("<WORKSPACE>/data/extensions/x1_followup/v8")
PADX = Path("<WORKSPACE>/data/extensions/a7_a8_pad/padx"); P27W = Path("<WORKSPACE>/data/p27_padufes")
import numpy as np, pandas as pd


def spend(): return (time.time() - T0) / 3600 * RATE
def log(rec):
    REC.mkdir(parents=True, exist_ok=True)
    with open(REC / "run_log.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}, default=str) + "\n")
def guard(stage, h):
    f = h * RATE; s = spend(); ok = s + f + max(1.0, 0.15 * f) <= CAP and time.time() + h * 3600 <= END
    log({"event": f"gate {stage}", "spend": round(s, 4), "forecast_usd": round(f, 3), "ok": ok})
    if not ok: raise SystemExit(f"blocked: budget/time gate for {stage}")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ GPU: the only missing ring renders
def extract():
    guard("extract", 0.5)
    sys.path[:0] = [str(ROOT / "scripts/replication/v8"), str(ROOT / "scripts/replication/arm_v3"), str(ROOT / "scripts/replication")]
    import v8feats as VF
    from PIL import Image
    md = pd.read_csv(P27W / "table.csv"); M = np.load(P27W / "masks224.npy"); Mp = {n: M[i] for i, n in enumerate(md.img_id)}
    VF.OUT = RING
    for v in ("inside", "outside"):
        names = sorted(p.name for p in (PADX / v).glob("*.png")); assert len(names) == 772, (v, len(names))
        pd.DataFrame({"name": names}).to_csv(RING / f"padx_{v}_names.csv", index=False)
        VF.run(None, "pd", ["ring"], names=names, loader=(lambda n, v=v: np.asarray(Image.open(PADX / v / n).convert("RGB"))), M=Mp, tag=f"padx_{v}")
    log({"event": "padx ring extracted", **{v: sha(RING / f"padx_{v}_pd_ring.npy") for v in ("inside", "outside")}})


# ------------------------------------------------------------------ ring lookup for every A8 feature set
class Ring:
    def __init__(self):
        self.src = {}
    def _table(self, set_):
        if set_ in self.src: return self.src[set_]
        if set_ == "bcn":
            nm = pd.read_csv(FE / "feature_order.csv").image.astype(str).tolist(); A = np.load(FE / "v7.npy", mmap_mode="r"); off = 2048
        elif set_ in ("bcnloc_inside", "bcnloc_outside"):
            t = pd.read_csv(FE / "disc_table.csv"); nm = t.image[t.feasible].astype(str).tolist(); A = np.load(FE / f"disc_{set_[7:]}_v7.npy", mmap_mode="r"); off = 2048
        elif set_ == "padloc_clean": nm = pd.read_csv(V8 / "pad_names.csv").name.astype(str).tolist(); A = np.load(V8 / "pad_pd_ring.npy", mmap_mode="r"); off = 0
        elif set_ in ("padloc_inside", "padloc_outside"): nm = pd.read_csv(V8 / f"{set_}_names.csv").name.astype(str).tolist(); A = np.load(V8 / f"{set_}_pd_ring.npy", mmap_mode="r"); off = 0
        elif set_ in ("padx_inside", "padx_outside"): nm = pd.read_csv(RING / f"{set_}_names.csv").name.astype(str).tolist(); A = np.load(RING / f"{set_}_pd_ring.npy", mmap_mode="r"); off = 0
        elif set_ == "cbd224": nm = pd.read_csv(V8 / "a3_cbd224_names.csv").name.astype(str).tolist(); A = np.load(V8 / "a3_cbd224_pd_ring.npy", mmap_mode="r"); off = 0
        elif set_ in ("cbdloc_inside", "cbdloc_outside"): nm = pd.read_csv(V8 / f"a3_{set_}_names.csv").name.astype(str).tolist(); A = np.load(V8 / f"a3_{set_}_pd_ring.npy", mmap_mode="r"); off = 0
        else: raise KeyError(f"no ring cache for {set_}")
        assert len(nm) == len(A) and len(set(nm)) == len(nm), set_
        self.src[set_] = ({n: i for i, n in enumerate(nm)}, A, off); return self.src[set_]
    def get(self, set_, keys):
        pos, A, off = self._table(set_); F = np.asarray(A[[pos[str(k)] for k in keys]], np.float64)[:, off:off + 2048]
        assert F.shape[1] == 2048 and np.isfinite(F).all(); return [F[:, :1024], F[:, 1024:]]


def ctx():
    """Frozen A8 / X1 / X2 modules with stages._w and x1.TagFeats.w returning the four W blocks + two ring blocks."""
    sys.argv = ["x2_run.py", f"t4zb_{CMD}"]
    sp = ilu.spec_from_file_location("x2_run_frozen_t4zb", EXT / "x2/x2_run.py"); XR = ilu.module_from_spec(sp); sys.modules["x2_run_frozen_t4zb"] = XR; sp.loader.exec_module(XR)
    import stages as St, data as Dt
    rg = Ring(); w0 = St._w
    def _w(set_, keys, root=None): keys = list(map(str, keys)); return list(w0(set_, keys, root)) + rg.get(set_, keys)
    St._w = _w
    T = XR.x1.TagFeats; w1 = T.w
    def tw(self, names): return list(w1(self, names)) + (lambda F: [F[:, :1024], F[:, 1024:]])(self.l(names)[:, 2048:])
    T.w = tw
    return XR, St, Dt


def fit_t4z(S, C, lam, X):
    """stages.fit8('T4') generalised to any number of blocks (identical maths: d x d within-class LEACE on eligible flags, PairHead)."""
    import vf as VFm
    Bt, yt, orig, var, A = S["trip"]; used = VFm.eligible(A, yt); tf = lambda B: B
    if used:
        cut = np.cumsum([0] + [b.shape[1] for b in Bt]); fm = X.leace_dxd(np.concatenate(Bt, 1), yt, A[:, used])
        tf = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(len(cut) - 1)])(fm(np.concatenate(B, 1)))
        Bt = tf(Bt)
    h = X.PairHead(C, lam).fit(Bt, yt, orig, var); h.used = used
    return h, tf


def t4_choices():
    out = {}
    for st in ("a8", "a8_p3"):
        for c in json.load(open(ROOT / f"results/extensions/a7_a8_pad/choices_{st}.json"))["choices"]:
            if c.get("arm") == "T4" and c.get("dataset") in ("pad", "bcn", "cbd"): out[(c["dataset"], c["split"])] = c
    return out


def score():
    guard("score", 1.5); XR, St, Dt = ctx(); X = XR.X; Dt.cpu_leace(); CH = t4_choices(); rec = []
    with open(OUT / "score.started.json", "x") as fh: json.dump({"t": time.strftime("%F %T", time.gmtime()), "registration": REG}, fh)
    D = Dt.LOC["bcn"]()[0]; cfg, elig, dmap, F = XR.a9_inputs()
    for ds in ("pad", "bcn", "cbd"):
        raw, ss = XR.p1b_sets(ds); arr = {}
        for j, S in enumerate(ss):
            c = CH[(ds, S["split"])]; t = time.time(); idt = np.asarray(S["test"]["clean"][3]).astype(str)
            assert len(S["trip"][0]) == 6 and all(len(S["test"][v][0]) == 6 for v in ("inside", "outside", "clean"))
            h, tf = fit_t4z(S, c["C"], c["lambda"], X); mf = X.material_failure(h)
            views = {(v, "reversed"): S["test"][v][0] for v in ("inside", "outside")}; views[("clean", "clean")] = S["test"]["clean"][0]
            if ds == "bcn":
                oh, pk, pn, fold, kid, _ = XR.hair_order(D, j, idt, elig); views.update({("H",) + k: b for k, b in XR.hair_views(S, oh, pk, pn, F).items()})
                arr[f"{S['split']}|H|y"] = fold[0]; arr[f"{S['split']}|H|g"] = np.asarray(fold[1]).astype(str); arr[f"{S['split']}|H|pk"] = pk
            for k, B in views.items():
                p = h.predict_proba(tf(B))[:, 1]; assert np.isfinite(p).all(); arr[f"{S['split']}|{'|'.join(k)}"] = p
            arr[f"{S['split']}|ids"] = idt; arr[f"{S['split']}|y"] = np.asarray(S["test"]["clean"][1]); arr[f"{S['split']}|g"] = np.asarray(S["test"]["clean"][2]).astype(str)
            for v in ("inside", "outside"): arr[f"{S['split']}|iv|{v}"] = np.asarray(S["test"][v][4], bool)
            Bt, yt, orig, var, _ = S["trip"]; arr[f"{S['split']}|train_prev"] = np.float64(yt[: S["n_orig"]].mean())
            r = {"dataset": ds, "split": S["split"], "C": c["C"], "lambda": c["lambda"], "converged": bool(h.converged), "n_iter": int(h.n_iter),
                 "material_failure": mf, "used_flags": list(map(int, h.used)), "minutes": round((time.time() - t) / 60, 2)}
            rec.append(r); print("t4zb", r, flush=True)
        np.savez_compressed(OUT / f"pred_{ds}.npz", **arr)
    json.dump(rec, open(OUT / "fits.json", "w"), indent=1)
    log({"event": "score complete", "fits": rec, **{f"pred_{d}": sha(OUT / f"pred_{d}.npz") for d in ("pad", "bcn", "cbd")}})



# ------------------------------------------------------------------ tables (saved predictions only)
def _thr(y, p, t):
    pr = p >= t; sens = float((pr & (y == 1)).sum() / max((y == 1).sum(), 1)); spec = float((~pr & (y == 0)).sum() / max((y == 0).sum(), 1)); return sens, spec, (sens + spec) / 2


def tables():
    guard("tables", 0.5); XR, St, Dt = ctx(); X = XR.X; x1 = XR.x1; rows = []; fits = json.load(open(OUT / "fits.json"))
    for ds in ("pad", "bcn", "cbd"):
        z = dict(np.load(OUT / f"pred_{ds}.npz", allow_pickle=False)); spl = [f["split"] for f in fits if f["dataset"] == ds]
        sv = x1._saved8(ds); sv = sv[sv.arm == "T4"]; ref = St.accepted_reference_predictions(ds) if ds != "cbd" else {}
        A0 = ref.get("A0"); folds, P, prev = [], {}, []
        for s in spl:
            ids = z[f"{s}|ids"].astype(str); y = z[f"{s}|y"]; folds.append((y, z[f"{s}|g"])); prev.append(float(z[f"{s}|train_prev"]))
            def put(arm, v, w, p): P.setdefault((arm, v, w), []).append(np.c_[1 - p, p])
            for v in ("inside", "outside"):
                put("T4-Z", v, "reversed", z[f"{s}|{v}|reversed"]); put("T4-Z", v, "clean", z[f"{s}|clean|clean"])
                for arm, df in (("T4", sv), ("A0", A0)):
                    if df is None: continue
                    for w in ("reversed", "clean"):
                        pv = "clean" if (w == "clean" and (df.position == "clean").any()) else v; q = df[(df.split == s) & (df.position == pv) & (df.test == w)].set_index("image").loc[ids]
                        assert (q.label.to_numpy() == y).all(), (ds, s, arm); put(arm, v, w, q.p1.to_numpy())
        E = St.Ev(folds, P); base = {"dataset": ds}
        for arm in ("T4-Z", "T4", "A0"):
            if not E.has((arm, "inside", "reversed")): continue
            for v in ("inside", "outside"):
                for w in ("reversed", "clean"):
                    iv = X.interval(E.d((arm, v, w))); rows.append({**base, "table": "1/2", "kind": "AUROC", "arm": arm, "position": v, "test": w, "value": E.pt((arm, v, w)), "lo95": iv["lo95"], "hi95": iv["hi95"]})
            rows.append({**base, "table": "3", "kind": "worse-position AUROC (reversed)", "arm": arm, "value": min(E.pt((arm, v, "reversed")) for v in ("inside", "outside")),
                         **{k: X.interval(np.minimum(E.d((arm, "inside", "reversed")), E.d((arm, "outside", "reversed"))))[k] for k in ("lo95", "hi95")}})
        for b in ("T4", "A0"):
            if not E.has((b, "inside", "reversed")): continue
            for v in ("inside", "outside"):
                for w in ("reversed", "clean"):
                    iv = X.interval(E.d(("T4-Z", v, w)) - E.d((b, v, w))); rows.append({**base, "table": "1", "kind": "paired difference AUROC", "arm": f"T4-Z - {b}", "position": v, "test": w,
                                                                                         "value": E.pt(("T4-Z", v, w)) - E.pt((b, v, w)), "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"]})
            iv = X.worse_position_contrast(E.d(("T4-Z", "inside", "reversed")), E.d(("T4-Z", "outside", "reversed")), E.d((b, "inside", "reversed")), E.d((b, "outside", "reversed")))
            rows.append({**base, "table": "3", "kind": "worse-position paired difference", "arm": f"T4-Z - {b}", "value": min(E.pt(("T4-Z", v, "reversed")) for v in ("inside", "outside")) - min(E.pt((b, v, "reversed")) for v in ("inside", "outside")),
                         "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"]})
        for arm in ("T4-Z", "T4"):                                                    # Table 4: thresholds 0.5 and training prevalence, min over positions
            for tn in ("0.5", "train_prevalence"):
                per = {v: np.mean([_thr(folds[j][0], P[(arm, v, "reversed")][j][:, 1], 0.5 if tn == "0.5" else prev[j]) for j in range(len(folds))], axis=0) for v in ("inside", "outside")}
                rows.append({**base, "table": "4", "kind": f"threshold {tn}", "arm": arm, "sensitivity": min(per[v][0] for v in per), "specificity": min(per[v][1] for v in per), "bacc": min(per[v][2] for v in per)})
    # hair (BCN, X1-A9 rows)
    z = dict(np.load(OUT / "pred_bcn.npz", allow_pickle=False)); spl = [f["split"] for f in fits if f["dataset"] == "bcn"]; fa, Pa, _, _ = x1.load_P("a9_bcn"); P = {}
    for j, s in enumerate(spl):
        assert (fa[j][0] == z[f"{s}|H|y"]).all() and (np.asarray(fa[j][1]).astype(str) == z[f"{s}|H|g"]).all(), "hair rows"
        for v in ("inside", "outside"):
            for t in ("hair", "neut", "disc"):
                P.setdefault(("T4-Z", v, t), []).append(np.c_[1 - z[f"{s}|H|{v}|{t}"], z[f"{s}|H|{v}|{t}"]]); P.setdefault(("T4", v, t), []).append(np.c_[1 - Pa[("T4", v, t)][j], Pa[("T4", v, t)][j]])
    E = St.Ev(fa, P)
    for t in ("hair", "neut"):
        for arm in ("T4-Z", "T4"):
            iv = X.interval(np.minimum(E.d((arm, "inside", t)), E.d((arm, "outside", t)))); rows.append({"dataset": "bcn", "table": "3", "kind": f"worse-position AUROC ({t})", "arm": arm,
                                                                                               "value": min(E.pt((arm, v, t)) for v in ("inside", "outside")), "lo95": iv["lo95"], "hi95": iv["hi95"]})
        iv = X.worse_position_contrast(E.d(("T4-Z", "inside", t)), E.d(("T4-Z", "outside", t)), E.d(("T4", "inside", t)), E.d(("T4", "outside", t)))
        rows.append({"dataset": "bcn", "table": "3", "kind": f"worse-position paired difference ({t})", "arm": "T4-Z - T4",
                     "value": min(E.pt(("T4-Z", v, t)) for v in ("inside", "outside")) - min(E.pt(("T4", v, t)) for v in ("inside", "outside")), "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"]})
    # Table 2: the closeout CBDebug intersection, same draws (baseline_audit.main with T4-Z injected; outputs redirected)
    import inspect
    sys.path.insert(0, str(EXT / "closeout")); import baseline_audit as BA
    zc = dict(np.load(OUT / "pred_cbd.npz", allow_pickle=False)); spl = [f["split"] for f in fits if f["dataset"] == "cbd"]; L0 = BA.load
    def load(root, name):
        f, Pp, IV = L0(root, name)
        if root == BA.X2P and name == "disc_cbd":
            for j, s in enumerate(spl):
                o = pd.Series(np.arange(len(zc[f"{s}|ids"])), index=zc[f"{s}|ids"].astype(str)).loc[np.asarray(f[j][1]).astype(str)].to_numpy()
                assert (zc[f"{s}|y"][o] == f[j][0]).all()
                for v in ("inside", "outside"):
                    Pp.setdefault(("T4-Z", v, "reversed"), []).append(zc[f"{s}|{v}|reversed"][o]); Pp.setdefault(("T4-Z", v, "clean"), []).append(zc[f"{s}|clean|clean"][o])
        return f, Pp, IV
    src = inspect.getsource(BA.main).replace('"X2-D", "T4-prior", "balanced", "X3")', '"X2-D", "T4-prior", "balanced", "X3", "T4-Z")')
    assert '"T4-Z")' in src
    ns = dict(vars(BA)); ns.update(load=load, OUT=OUT / "table2"); exec(src, ns); ns["main"]()
    T2 = pd.read_csv(OUT / "table2/baseline_audit.csv"); T2 = T2[T2.method.isin(["CBDebug", "T4", "T4-Z"])]
    for _, r in T2.iterrows(): rows.append({"dataset": "cbd", "table": "2", "kind": r["kind"], "arm": r["method"], "test": r["test"], "value": r.get("auroc", r.get("delta")), "lo95": r["lo95"], "hi95": r["hi95"]})
    out = pd.DataFrame(rows); out.to_csv(OUT / "t4z_tables.csv", index=False); log({"event": "tables complete", "sha256": sha(OUT / "t4z_tables.csv")})
    pd.set_option("display.width", 250); print(out.round(4).to_string())


if __name__ == "__main__":
    REC.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    {"extract": extract, "score": score, "tables": tables}.get(CMD, lambda: print(__doc__))()
