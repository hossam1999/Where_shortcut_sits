"""A73 exploratory follow-up X1 (docs/extensions/x1_followup/AMENDMENT_X1.md; frozen before any X1 fit or score).  Exploratory ("x"):
reused evaluation data, no confirmatory claim.  Built on the am. 17 extension code (lanes, locks, budget gate, loaders, frozen heads,
bootstrap); nothing of am. 17 is changed or overwritten.  New private files: /workspace/data/extensions/x1_followup/; aggregates:
results/extensions/x1_followup/.

    python x1.py names              # CPU: label-free name lists (test union, disc-present union) for the GPU lane
    python x1.py a10_extract        # GPU: lesion masked||ring features with perturbed inference masks (registered renders unchanged)
    python x1.py p1a | p1b | a10_score | a11_place | a11_score   # CPU
    python x1.py a11_extract        # GPU
"""
import os, sys, json, time, hashlib
from pathlib import Path
ARGV = sys.argv[1:]; CMD = ARGV[0] if ARGV else "help"
GPU_CMDS = ("a10_extract", "a11_extract", "a9_extract", "p6_extract")
HERE = Path(__file__).resolve().parent; EXT = HERE.parent / "a7_a8_pad"; sys.path.insert(0, str(EXT))
sys.argv = ["run.py", "p4_extract" if CMD in GPU_CMDS else f"x1_{CMD}"]          # run.py picks the lane (threads, CUDA) from the stage name
import run as R
import numpy as np, pandas as pd
import core as X
PRIVX = Path("/workspace/data/extensions/x1_followup"); RESX1 = R.ROOT / "results/extensions/x1_followup"; STATUS1 = R.ROOT / "docs/extensions/x1_followup/STATUS.md"
POS = ("inside", "outside"); PERTS = ("ero5", "ero10", "dil5", "dil10", "tr10"); FAMILY_PERTS = ("ero5", "ero10", "dil5", "dil10")
EST = {"names": 0.1, "a10_extract": 4.0, "p1a": 1.5, "p1b": 3.0, "a10_score": 1.5, "a11_place": 0.3, "a11_extract": 2.5, "a11_score": 2.0, "a9_extract": 2.0, "a9_score": 1.5, "p6_extract": 5.0, "p6_score": 4.0}


def status(msg):
    line = f"- {time.strftime('%F %H:%M', time.gmtime())} UTC — {msg}"; print(line, flush=True)
    with open(STATUS1, "a") as f: f.write(line + "\n")


def sha1(s): return hashlib.sha1(str(s).encode()).hexdigest()


def manifest_add(rec):
    """X1's own manifest of private outputs (hashes only); the am. 17 manifest is not touched."""
    f = RESX1 / "x1_manifest.json"; RESX1.mkdir(parents=True, exist_ok=True); m = json.load(open(f)) if f.exists() else []
    m.append({**rec, "t": time.strftime("%F %H:%M UTC", time.gmtime())}); json.dump(m, open(f, "w"), indent=1)



# ------------------------------------------------------------------ X1 gate: the am. 17 queue / GPU / budget checks, recognising X1's own lane processes
def _x1_lane(lane):
    """{pid, stage, hours, t0} of a live X1 process holding that lane's lock (the am. 17 lane_state only recognises am. 17 processes)."""
    try: d = json.loads(R.lock_path(lane).read_text() or "{}")
    except (OSError, ValueError): return None
    if not d.get("pid") or d.get("released"): return None
    try: cmd = open(f"/proc/{int(d['pid'])}/cmdline", "rb").read().replace(b"\0", b" ").decode()
    except OSError: return None
    return d if "x1_followup/x1.py" in cmd else None


def x1_gpu_pids():
    st = _x1_lane("gpu")
    if st is None or not R.GPU_PIDS.exists(): return set()
    d = json.loads(R.GPU_PIDS.read_text()); return set(map(str, d.get("host_pids", []))) if d.get("lane_pid") == st.get("pid") else set()


def _other_hours(lane):
    other = sum(R.lane_remaining_hours(l) for l in ("cpu", "gpu") if l != lane)
    o = _x1_lane("gpu" if lane == "cpu" else "cpu")
    if o: other += max(0.0, float(o.get("hours", 0)) - (time.time() - float(o.get("t0", time.time()))) / 3600)
    return other


def gate(stage, hours):
    R._GATED.update(stage=stage, hours=float(hours)); lane = "gpu" if CMD in GPU_CMDS else "cpu"
    blk = lambda: R.queue_blockers(lane_pids=R.lane_gpu_pids() | x1_gpu_pids())
    b = blk()
    for _ in range(R.GPU_RECHECK_N):
        if not b or not all(str(x).startswith("GPU busy") for x in b): break
        time.sleep(R.GPU_RECHECK_S); b = blk()
    if b: print("BLOCKED", stage, *b, sep="\n  "); sys.exit(2)
    ok, info = R.budget_ok(hours, other_hours=_other_hours(lane))
    if not ok: print("BLOCKED", stage, "budget", info); sys.exit(2)
    print("gate ok", stage, info, flush=True); return info


# ------------------------------------------------------------------ names (CPU; writes ids only, no labels)
def names():
    gate("x1_names", EST["names"])
    with R.Lock():
        import data as Dt
        PRIVX.mkdir(parents=True, exist_ok=True); out = {}
        for ds in ("pad", "bcn"):
            D, _ = Dt.LOC[ds](); test, pres = [], {}
            for v in POS:
                pv = []
                for S in D[v]:
                    ids = np.asarray(S["test_ids"]).astype(str); p = np.asarray(S["pres_test"], bool)
                    test += list(ids); pv += list(ids[p])
                pres[v] = list(dict.fromkeys(pv))
            same = all(np.array_equal(np.asarray(Si["pres_test"], bool), np.asarray(So["pres_test"], bool)) and
                       np.array_equal(np.asarray(Si["test_ids"]).astype(str), np.asarray(So["test_ids"]).astype(str)) for Si, So in zip(D["inside"], D["outside"]))
            out[ds] = {"test": list(dict.fromkeys(test)), "present": pres, "presence_same_for_positions": bool(same)}
            json.dump(out[ds], open(PRIVX / f"names_{ds}.json", "w"))
        status("X1 name lists (ids only): " + "; ".join(f"{d}: test {len(o['test'])}, disc-present {len(o['present']['inside'])} / {len(o['present']['outside'])}, "
                                                    f"presence identical across positions {o['presence_same_for_positions']}" for d, o in out.items()))


# ------------------------------------------------------------------ A10 mask perturbations (224 grid)
def perturb(m, kind):
    """AMENDMENT_X1 X1-P3.  m: 224 x 224 {0, 1}; returns uint8 {0, 1}.  r_eq = sqrt(|M| / pi)."""
    from scipy import ndimage
    b = np.asarray(m).astype(bool); r = float(np.sqrt(b.sum() / np.pi))
    if kind == "orig": o = b
    elif kind.startswith("ero"): o = b & (ndimage.distance_transform_edt(b) > int(kind[3:]) / 100 * r)
    elif kind.startswith("dil"): o = b | (ndimage.distance_transform_edt(~b) <= int(kind[3:]) / 100 * r)
    elif kind == "tr10":
        s = int(round(0.10 * r)); o = np.zeros_like(b)
        if s < b.shape[1]: o[:, s:] = b[:, :b.shape[1] - s]
    else: raise KeyError(kind)
    return o.astype(np.uint8)


def mask_valid(m): s = int(np.asarray(m).sum()); return 0 < s < np.asarray(m).size


def a10_tag(ds, p, part): return f"x10_{ds}_{p}_{part}"


def a10_extract():
    """GPU lane.  Registered clean images and registered disc renders (P27 / LOC render on the fly; geometry == registered, checked) with
    the lesion views computed from perturbed masks.  Parts: clean (test union), inside / outside (disc-present union).  Plus the PAD
    pipeline-identity check (orig masks, clean)."""
    gate("x1_a10_extract", EST["a10_extract"])
    with R.Lock():
        sys.path[:0] = [str(R.ROOT / "scripts/replication/final"), str(R.ROOT / "scripts/replication/v8"), str(R.ROOT / "scripts/replication/v7l_p1")]
        import v8feats as VF, p4
        R.gpu_lane_start(); VF.OUT = PRIVX / "v8"; VF.OUT.mkdir(parents=True, exist_ok=True); log = []
        for ds in ("pad", "bcn"):
            cfg = p4.setup(ds); nm = json.load(open(PRIVX / f"names_{ds}.json"))
            for n in nm["present"]["inside"][:10]:
                for v in POS: assert (p4.render_disc(cfg["src"](n), cfg["place"](n, v)) == cfg["registered"](n, cfg["place"](n, v))).all(), ("render != registered", ds, n, v)
            jobs = ([("orig", "clean")] if ds == "pad" else []) + [(p, part) for p in PERTS for part in ("clean", "inside", "outside")]
            for p, part in jobs:
                names_ = nm["test"] if part == "clean" else nm["present"][part]
                Mp = {n: perturb(cfg["M"][n], p) for n in names_}; bad = [n for n in names_ if not mask_valid(Mp[n])]
                ok = [n for n in names_ if mask_valid(Mp[n])]                          # invalid masks are not encoded (excluded, reported)
                loader = cfg["src"] if part == "clean" else (lambda n, v=part, cfg=cfg: cfg["registered"](n, cfg["place"](n, v)))
                tag = a10_tag(ds, p, part); pd.DataFrame({"name": ok}).to_csv(PRIVX / f"{tag}_names.csv", index=False)
                VF.run(None, "pd", ["masked", "ring"], names=ok, loader=loader, M=Mp, tag=tag); log.append({"dataset": ds, "perturbation": p, "part": part, "images": len(ok), "invalid": len(bad)})
                print("X10_DONE", ds, p, part, len(ok), "invalid", len(bad), flush=True)
        RESX1.mkdir(parents=True, exist_ok=True); pd.DataFrame(log).to_csv(RESX1 / "a10_extraction_log.csv", index=False)
        manifest_add({"stage": "x1 a10_extract", "files": R.file_hashes(sorted((PRIVX / "v8").glob("x10_*.npy")))})
        (PRIVX / "a10_extract.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        status(f"A10 extraction (GPU lane): perturbed-mask lesion views for PAD / BCN, {sum(r['images'] for r in log)} image-views; invalid masks excluded "
               f"{sum(r['invalid'] for r in log)} (results/extensions/x1_followup/a10_extraction_log.csv). Renders unchanged (registered geometry, checked).")



# ------------------------------------------------------------------ shared evaluation (am. 17 FoldBoot / Ev, shared draws)
def save_P(name, folds, P, IV=None, extra=None):
    """Private: per-split labels / groups and every per-split probability array, for regeneration without any fit."""
    arr = {}
    for j, (y, g) in enumerate(folds): arr[f"f{j}|y"] = np.asarray(y); g = np.asarray(g); arr[f"f{j}|g"] = g if g.dtype.kind in "iufb" else g.astype(str)
    keys = sorted(P, key=repr)
    for q, k in enumerate(keys):
        for j, p in enumerate(P[k]): arr[f"k{q}|f{j}"] = np.asarray(p, np.float64)
    for v, ms in (IV or {}).items():
        for j, m in enumerate(ms): arr[f"iv|{v}|f{j}"] = np.asarray(m, bool)
    PRIVX.mkdir(parents=True, exist_ok=True); np.savez_compressed(PRIVX / f"preds_{name}.npz", **arr)
    json.dump({"n_folds": len(folds), "keys": [list(k) for k in keys], "iv": sorted(IV or {}), "extra": extra or {}}, open(PRIVX / f"preds_{name}.json", "w"))


def load_P(name):
    idx = json.load(open(PRIVX / f"preds_{name}.json")); n = idx["n_folds"]
    with np.load(PRIVX / f"preds_{name}.npz", allow_pickle=False) as z:
        folds = [(z[f"f{j}|y"], z[f"f{j}|g"]) for j in range(n)]
        P = {tuple(k): [z[f"k{q}|f{j}"] for j in range(n)] for q, k in enumerate(idx["keys"])}
        IV = {v: [z[f"iv|{v}|f{j}"] for j in range(n)] for v in idx["iv"]}
    return folds, P, IV, idx["extra"]


def Ev(folds, P):
    import stages as St
    return St.Ev(folds, {k: [np.c_[1 - p, p] for p in ps] for k, ps in P.items()})


def _d(E, arm, pos, test, m="auroc"):
    """(per-draw values, point) for one position, or the worst position (min inside / outside, recomputed in every draw)."""
    if pos == "worst":
        return np.minimum(E.d((arm, "inside", test), m), E.d((arm, "outside", test), m)), min(E.pt((arm, "inside", test), m), E.pt((arm, "outside", test), m))
    if pos == "interaction":                                                     # outside - inside
        return E.d((arm, "outside", test), m) - E.d((arm, "inside", test), m), E.pt((arm, "outside", test), m) - E.pt((arm, "inside", test), m)
    return E.d((arm, pos, test), m), E.pt((arm, pos, test), m)


def contrast_row(base, E, a, b, pos, test, k=1, family="descriptive", m="auroc", label=None):
    da, pa = _d(E, a, pos, test, m); db, pb = _d(E, b, pos, test, m); iv = X.interval(da - db, k)
    return {"mark": "x", **base, "family": family, "contrast": label or f"{a} - {b}", "a": a, "b": b, "position": pos, "test": test, "metric": m,
            "value": pa - pb, "a_value": pa, "b_value": pb, "lo95": iv["lo95"], "hi95": iv["hi95"], "lo_adj": iv["lo"] if k > 1 else iv["lo95"],
            "hi_adj": iv["hi"] if k > 1 else iv["hi95"], "p": iv["p"], "p_adj": min(1.0, iv["p"] * k), "k": k, "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]}


def metric_rows(base, E, folds, P, IV, tests, ref="clean"):
    """Per arm / position / test: AUROC, BACC, sensitivity, specificity (threshold 0.5) with 95 % intervals; worst position; clean -> test
    shifts and decision flips by class on the intervened rows."""
    rows = []; y = np.concatenate([f[0] for f in folds]); arms = sorted({k[0] for k in P})
    for arm in arms:
        for t in tests:
            for pos in ("inside", "outside", "worst"):
                if pos != "worst" and (arm, pos, t) not in P: continue
                if pos == "worst" and not all((arm, v, t) in P for v in POS): continue
                r = {"mark": "x", **base, "kind": "arm", "arm": arm, "position": pos, "test": t}
                for m in X.BIN_METRICS:
                    d, pt = _d(E, arm, pos, t, m); iv = X.interval(d); r.update({m: pt, f"{m}_lo95": iv["lo95"], f"{m}_hi95": iv["hi95"]})
                    if m == "auroc": r.update(n_usable=iv["n_usable"], n_undefined=iv["n_undefined"])
                rows.append(r)
            if t == ref: continue
            for v in POS:
                if (arm, v, t) not in P or (arm, v, ref) not in P or v not in IV: continue
                pc = np.concatenate(P[(arm, v, ref)]); pv = np.concatenate(P[(arm, v, t)]); iv_ = np.concatenate(IV[v])
                rows += [{"mark": "x", **r_} for r_ in X.sensitivity_rows(pc, pv, y, iv_, **base, kind=f"{ref} -> {t} shift", arm=arm, test=t, position=v)]
    return rows


def counts(base, folds):
    return [{"mark": "x", **base, "kind": "counts", "n_images": int(sum(len(f[0]) for f in folds)), "n_groups": int(sum(len(set(map(str, f[1]))) for f in folds)),
             "n_splits": len(folds), "n_positive": int(sum(int(np.sum(f[0])) for f in folds))}]


def p4_ckpt(ds, split, v, kind):
    """Read-only: a verified P4 checkpoint unit's arrays (sha1 checked against its record)."""
    d = R.PRIV / "checkpoints" / f"p4_{ds}"; n = f"{ds}__{split}__{v}__{kind}"; rec = json.load(open(d / f"{n}.json")); a = d / f"{n}.npz"
    assert R._sha(a) == rec["sha1"], ("P4 checkpoint corrupted", a)
    with np.load(a, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def t_order(ds, split, P4T):
    """Image order of the P4 T-head unit = the saved A8 predictions' order; verified: P4 T1 inside disc == saved A8 T1 inside (< 1e-9)."""
    r8 = pd.read_csv(R.PRIV / f"a8_predictions_{ds}.csv.gz", dtype={"image": str, "split": str}); q = r8[(r8.split == split) & (r8.arm == "T1") & (r8.position == "inside")]
    assert np.abs(q.p1.to_numpy() - P4T["T1|inside|disc"]).max() < 1e-9, ("T-head order", ds, split); return q.image.to_numpy().astype(str)


# ------------------------------------------------------------------ X1-P1A: A3 / A4 attribution
P1A_TESTS = ("disc", "square", "neutral", "nochange", "clean")


def saved_a3(ds):
    """The A7 stage's saved A3 predictions, only if its results mark the A3 reference accepted (the am. 17 acceptance rule, |dAUROC| <= 0.005
    vs published; stages.accepted_reference_predictions applies the same rule but does not list A3)."""
    r = pd.read_csv(R.RESX / "a7_results.csv"); st = set(r[(r.dataset == ds) & (r.kind == "arm") & (r.arm == "A3")].reference_status.astype(str))
    assert len(st) == 1 and next(iter(st)).startswith("accepted"), ("A3 reference not accepted", ds, st)
    P = pd.read_csv(R.PRIV / "a7_predictions.csv.gz", dtype={"image": str, "group": str, "split": str}); return P[(P.dataset == ds) & (P.arm == "A3")]


def p1a_compute(ds, ck):
    import data as Dt, stages as St, ablate, p4
    VFm = Dt.cpu_leace(); D, _ = Dt.LOC[ds](); cfg = p4.setup(ds); a3_ref = saved_a3(ds)
    FV = {(var, v): p4.VarFeats(cfg, tag) for var, v, tag in p4.variant_tags(cfg)}; P, IV, folds, info = {}, {v: [] for v in POS}, None, []
    for v in POS:
        fl = []
        for s, S in enumerate(D[v]):
            B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; pres = np.asarray(S["pres_test"], bool); ids = np.asarray(S["test_ids"]).astype(str); pn = list(ids[pres])
            ref3 = a3_ref; ref3 = ref3[(ref3.split == S["split"]) & (ref3.position == v) & (ref3.test == "reversed")].set_index("image").loc[ids].p1.to_numpy()
            vb = {var: FV[(var, v if var != "nochange" else "any")] for var in ("square", "neutral", "nochange")}; vb = {var: f.w(pn) + [f.l(pn)] for var, f in vb.items()}
            Bt = [b[ix["test"]] for b in B]; Bc = [b[ix["clean"]] for b in B]; s3 = tuple(Dt.locked(ds, "A3", v)[0][s]); s4 = tuple(Dt.locked(ds, "A4", v)[0][s])
            el = VFm.eligible(A[tr], yy[tr]); P4A = p4_ckpt(ds, S["split"], v, "A-heads")
            def fn():
                out = {}
                with p4.ref_threads(p4.A7_SCORE_THREADS):                          # the A3 reference is the A7 stage's saved prediction (6 threads)
                    for lab, (a_, c_) in (("A3", s3), ("A4-noL", s4)):
                        h = ablate.Arm("A3", a_, c_).fit([b[tr] for b in B], yy[tr], A[tr]); pdisc = h.predict_proba(Bt)[:, 1]
                        if lab == "A3": assert np.abs(pdisc - ref3).max() < 1e-9, ("X1 A3 != scored A3", ds, v, S["split"], float(np.abs(pdisc - ref3).max()))
                        if lab == "A4-noL" and not el: assert np.abs(pdisc - P4A["A4|disc"]).max() < 1e-9, ("A4-noL != A4 with no eligible flag", ds, v, S["split"])
                        out[f"{lab}|disc"] = pdisc; out[f"{lab}|clean"] = h.predict_proba(Bc)[:, 1]
                        for var in ("square", "neutral", "nochange"): out[f"{lab}|{var}"] = h.predict_proba(p4.variant_blocks(Bt, pres, vb[var]))[:, 1]
                return out, {"eligible_flags": len(el)}
            meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(B, A, yy, vb), "split": X.hash_arrays(S["split_ids"], S["y_test"], S["groups_test"], S["pres_test"], ids),
                    "config": X.hash_arrays(json.loads(json.dumps({"A3": s3, "A4": s4, "ref": X.hash_arrays(ref3), "threads": p4.A7_SCORE_THREADS})))}
            arr, inf = ck.run((ds, S["split"], v, "A3+A4noL"), meta, fn); info.append({"dataset": ds, "split": S["split"], "position": v, "A3_setting": s3, "A4_setting": s4, **inf})
            for arm in ("A1", "A4", "A7"):
                for w in P1A_TESTS: P.setdefault((arm, v, w), []).append(P4A[f"{arm}|{w}"])
            for arm in ("A3", "A4-noL"):
                for w in P1A_TESTS: P.setdefault((arm, v, w), []).append(arr[f"{arm}|{w}"])
            IV[v].append(pres); fl.append((S["y_test"], S["groups_test"]))
        folds = folds or fl
    for s, S in enumerate(D["inside"]):                                                # T1-T4 (shared heads) from the P4 T-head units, reordered by image id
        P4T = p4_ckpt(ds, S["split"], "both", "T-heads"); o = t_order(ds, S["split"], P4T); ids = np.asarray(S["test_ids"]).astype(str); pos_ = pd.Series(np.arange(len(o)), index=o).loc[ids].to_numpy()
        for arm in ("T1", "T2", "T3", "T4"):
            for v in POS:
                for w in P1A_TESTS: P.setdefault((arm, v, w), []).append(P4T[f"{arm}|{v}|{w}"][pos_])
    P = {k: p for k, p in P.items() if len(p) == len(folds)}
    return folds, P, IV, info


P1A_PRIMARY = [("A4", "A3")]; P1A_SECONDARY = [("A4", "A4-noL"), ("A3", "A1"), ("A7", "A3")]


def p1a_rows(ds, folds, P, IV):
    base = {"study": "x1_p1a", "dataset": ds}; E = Ev(folds, P); rows = counts(base, folds) + metric_rows(base, E, folds, P, IV, P1A_TESTS)
    for a, b in P1A_PRIMARY: rows.append(contrast_row(base, E, a, b, "worst", "square", 2, "primary (k = 2: PAD, BCN)"))
    for a, b in P1A_SECONDARY: rows.append(contrast_row(base, E, a, b, "worst", "square", 3, "secondary (k = 3 per dataset)"))
    for a, b in P1A_PRIMARY + P1A_SECONDARY + [("A4-noL", "A3"), ("A7", "A4"), ("T4", "A4"), ("T1", "A3")]:
        for t in P1A_TESTS:
            for pos in ("inside", "outside", "worst", "interaction"):
                if t == "clean" and pos in ("worst", "interaction") and False: continue
                if all((x, v, t) in P for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, pos, t))
            for m in ("bacc", "sensitivity", "specificity"):
                if all((x, v, t) in P for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, "worst", t, m=m))
    return rows


def p1a():
    gate("x1_p1a", EST["p1a"])
    with R.Lock():
        mk = R.Marker(R.marker_key("x1_p1a", "pad+bcn", "all", "all", {"amendment": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md")}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_p1a"}) == "resume": print("resuming an interrupted X1-P1A score", flush=True)
        ck = R.Checkpoints("x1_p1a", root=PRIVX / "checkpoints"); rows, info = [], []
        for ds in ("pad", "bcn"):
            folds, P, IV, inf = p1a_compute(ds, ck); save_P(f"p1a_{ds}", folds, P, IV); rows += p1a_rows(ds, folds, P, IV); info += inf
        RESX1.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(RESX1 / "p1a_attribution.csv", index=False); pd.DataFrame(info).to_csv(RESX1 / "p1a_fits.csv", index=False)
        mk.finish({"study": "x1_p1a", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-P1A scored (x): {len(rows)} rows (results/extensions/x1_followup/p1a_attribution.csv); A3 refits reproduce the A7 stage's saved A3 predictions (< 1e-9); "
               f"units computed {len(ck.computed)}, reused {len(ck.reused)}.")


# ------------------------------------------------------------------ X1-P2 (A9): donors (Addendum A)
DON = Path("/workspace/data/x1_donors/mendeley_j5ywpd2p27_v2/extracted/A skin lesion hair mask dataset with fine-grained annotations")
ISIC18_GT = Path("/workspace/data/isic2018/ISIC2018_Task1_Training_GroundTruth"); BCN_DIR = Path("/workspace/data/p26_panderm/bcn/BCN20000")
D224 = 27


def _phash_file(f):
    import imagehash
    from PIL import Image
    with Image.open(f) as im: return str(f.name), int(str(imagehash.phash(im.convert("RGB"))), 16)


def _grid(a, nearest=True):
    from PIL import Image
    return np.asarray(Image.fromarray(a).resize((224, 224), Image.NEAREST if nearest else Image.BILINEAR))


def donor_instance(hair, lesion):
    """Addendum A: hair (224 grid, bool) minus pixels within 2 px of the donor lesion; the 27 x 27 window not meeting the dilated lesion with
    the most hair pixels (ties -> smallest (y, x)).  Returns (y, x, window mask) or None."""
    from scipy import ndimage
    les = ndimage.binary_dilation(lesion, iterations=2); h = hair & ~les
    ii = np.pad(h.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1); li = np.pad(les.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win = lambda I: I[D224:, D224:] - I[:-D224, D224:] - I[D224:, :-D224] + I[:-D224, :-D224]
    cnt = win(ii).astype(float); cnt[win(li) > 0] = -1
    if cnt.max() <= 0: return None
    y, x = np.argwhere(cnt == cnt.max())[0]; return int(y), int(x), h[y:y + D224, x:x + D224].copy()


def a9_donors():
    """CPU, label-free: donor audit (Addendum A).  Private per-donor table; aggregate counts committed."""
    gate("x1_a9_donors", 0.3)
    from concurrent.futures import ProcessPoolExecutor
    from PIL import Image
    ids = sorted(f.stem for f in (DON / "dermoscopic_image").glob("*.png")); rows = []
    bcn = pd.read_csv(BCN_DIR / "bcn20000.csv"); ham = pd.read_csv("/workspace/data/ham_seg/HAM10000_metadata.csv")
    m19 = pd.read_csv("/workspace/data/isic2019/ISIC_2019_Training_Metadata.csv"); l19 = dict(zip(m19.image, m19.lesion_id))
    bcn_ids = set(bcn.isic_id); bcn_l19 = {l19.get(i) for i in bcn.isic_id} - {None, np.nan}; bcn_l19 = {x for x in bcn_l19 if isinstance(x, str)}
    with ProcessPoolExecutor(4) as ex: hb = dict(ex.map(_phash_file, sorted(f for f in (BCN_DIR / "images").iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")), chunksize=64))
    with ProcessPoolExecutor(4) as ex: hd = dict(ex.map(_phash_file, [DON / "dermoscopic_image" / f"{i}.png" for i in ids], chunksize=16))
    HB = np.array(list(hb.values()), dtype=np.uint64)
    for i in ids:
        r = {"donor": i}; h = np.uint64(hd[f"{i}.png"]); r["min_hamming_bcn"] = int(min(bin(int(x)).count("1") for x in (HB ^ h)))
        r["id_in_bcn"] = i in bcn_ids; r["id_in_ham"] = i in set(ham.image_id); r["lesion_in_bcn"] = isinstance(l19.get(i), str) and l19.get(i) in bcn_l19
        im = Image.open(DON / "dermoscopic_image" / f"{i}.png"); r["w"], r["h"] = im.size
        gt = ISIC18_GT / f"{i}_segmentation.png"; r["has_lesion_mask"] = gt.exists()
        hm = np.asarray(Image.open(DON / "hair_mask" / f"{i}.png").convert("L")) > 127; r["hair_px_native"] = int(hm.sum())
        if gt.exists():
            G = Image.open(gt).convert("L"); src = R.ROOT and Path("/workspace/data/isic2018/ISIC2018_Task1-2_Training_Input") / f"{i}.jpg"
            if G.size != (hm.shape[1], hm.shape[0]):                                  # the donor set stores 512 x 512 resizes of the ISIC 2018 images
                G = G.resize((hm.shape[1], hm.shape[0]), Image.NEAREST)
            les = np.asarray(G) > 127
            if src.exists():                                                         # provenance / geometry check: resized ISIC original vs donor image
                a0 = np.asarray(Image.open(src).convert("RGB").resize((hm.shape[1], hm.shape[0]), Image.BILINEAR), np.float32)
                r["mad_vs_isic2018"] = float(np.abs(a0 - np.asarray(im.convert("RGB"), np.float32)).mean())
            inst = donor_instance(_grid(hm.astype(np.uint8) * 255) > 127, _grid(les.astype(np.uint8) * 255) > 127)
            if inst: r.update(win_y=inst[0], win_x=inst[1], win_hair_frac=float(inst[2].mean()), win_hair_px=int(inst[2].sum()))
        r["eligible"] = bool(not r["id_in_bcn"] and not r["id_in_ham"] and not r["lesion_in_bcn"] and r["min_hamming_bcn"] > 8 and r["has_lesion_mask"]
                             and r["hair_px_native"] > 0 and r.get("win_hair_frac", 0) >= 0.10 and r.get("mad_vs_isic2018", 99) < 10)
        rows.append(r)
    T = pd.DataFrame(rows); PRIVX.mkdir(parents=True, exist_ok=True); T.to_csv(PRIVX / "a9_donors.csv", index=False)
    agg = {"donors": len(T), "id_in_bcn": int(T.id_in_bcn.sum()), "id_in_ham": int(T.id_in_ham.sum()), "lesion_in_bcn": int(T.lesion_in_bcn.sum()),
           "phash_hamming_le8_to_bcn": int((T.min_hamming_bcn <= 8).sum()), "no_lesion_mask": int((~T.has_lesion_mask).sum()), "empty_hair": int((T.hair_px_native == 0).sum()),
           "window_hair_frac_lt_0.10": int((T.win_hair_frac.fillna(0) < 0.10).sum()), "geometry_mismatch_vs_isic2018": int((T.get("mad_vs_isic2018", pd.Series(99, index=T.index)).fillna(99) >= 10).sum()),
           "mad_vs_isic2018_median": float(T.mad_vs_isic2018.median()) if "mad_vs_isic2018" in T else None, "eligible": int(T.eligible.sum()), "bcn_images_hashed": len(hb),
           "window_hair_frac_eligible_median": float(T[T.eligible].win_hair_frac.median()) if T.eligible.any() else None}
    RESX1.mkdir(parents=True, exist_ok=True); json.dump(agg, open(RESX1 / "a9_donor_audit.json", "w"), indent=1)
    status(f"A9 donor audit (label-free): {agg}")


# ------------------------------------------------------------------ X1-P1B: triplet mechanism controls
P1B_DS = ("pad", "bcn", "ham", "cbd"); P1B_PRIMARY = [("C2", "C1"), ("C3", "C2"), ("C3", "C0"), ("C5", "C3"), ("C6", "C4")]
SAVED_C = {"C1": "T0", "C3": "T1", "C4": "T2", "C5": "T3", "C6": "T4"}


def push(msg, files):
    import subprocess
    r = subprocess.run([str(EXT / "push.sh"), msg, *[str(Path(f).resolve().relative_to(R.ROOT)) for f in files]], cwd=R.ROOT); return r.returncode


def c_rows(arm, S, ids_tr):
    """Training rows of C0 / C2 / C7 from the A8 triplet stack [clean n; inside n; outside n] (row k * n + i = original i, view k)."""
    blocks, y, orig, var, A = S["trip"]; n = S["n_orig"]; yo = y[:n]
    if arm == "C0": rows = np.arange(n)
    else:
        view = np.zeros(n, int)
        for c in (0, 1):
            idx = np.where(yo == c)[0]; order = idx[np.argsort([sha1(ids_tr[i]) for i in idx], kind="stable")]; view[order] = np.arange(len(order)) % 3
        rows = view * n + np.arange(n)
        if arm == "C7": rows = np.tile(rows, 3)
    return [b[rows] for b in blocks], y[rows], orig[rows], rows


def fit_c(arm, S, C, ids_tr):
    from sklearn.metrics import roc_auc_score
    B, yy, o, _ = c_rows(arm, S, ids_tr); h = X.PairHead(C).fit(B, yy, o, -np.ones(len(yy), int)); h.used = []
    return h, (lambda B: B), {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(S["val"][v][0])[:, 1])) for v in POS}


def _saved8(ds):
    f = R.PRIV / (f"a8_predictions_{ds}.csv.gz" if ds in ("pad", "bcn") else f"a8_p3_predictions_{ds}.csv.gz")
    return pd.read_csv(f, dtype={"image": str, "split": str})


def p1b():
    gate("x1_p1b", EST["p1b"])
    with R.Lock():
        import data as Dt, stages as St
        Dt.cpu_leace(); ck = R.Checkpoints("x1_p1b", root=PRIVX / "checkpoints"); chf = RESX1 / "choices_p1b.json"
        choices = json.load(open(chf)) if chf.exists() else None; sets = {}
        for ds in P1B_DS:
            raw = St.a8_raw_splits(ds); sets[ds] = (raw, St.a8_sets(ds, raw))
        if choices is None:                                                          # phase 1: validation only; frozen and pushed before any test prediction
            choices = []
            for ds in P1B_DS:
                for Sr, S in zip(*sets[ds]):
                    ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str)
                    for arm in ("C0", "C2", "C7"):
                        c, diag = St.select8(S, "T1", fit=lambda _a, S_, C_, l_, arm=arm, ids_tr=ids_tr: fit_c(arm, S_, C_, ids_tr))
                        _, _, _, rows = c_rows(arm, S, ids_tr); v = (rows % S["n_orig"]) if arm != "C0" else rows
                        mix = np.bincount(rows // S["n_orig"], minlength=3).tolist()
                        choices.append({"dataset": ds, "split": S["split"], "arm": arm, **c, "train_rows": int(len(rows)), "view_counts_clean_inside_outside": mix})
                        print("p1b dev", ds, S["split"], arm, c.get("C"), c.get("val_mean_auroc"), mix, flush=True)
            RESX1.mkdir(parents=True, exist_ok=True); json.dump({"study": "x1_p1b", "amendment_sha1": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"), "choices": choices}, open(chf, "w"), indent=1)
            status(f"FREEZE x1_p1b: choices_p1b.json (validation only) committed before any P1B test prediction (sha1 {R._sha(chf)}).")
            assert push("A73 X1-P1B: freeze C0 / C2 / C7 choices (validation only, before any test prediction)", [chf, STATUS1]) == 0, "push of the frozen P1B choices failed"
        else: choices = choices["choices"]
        mk = R.Marker(R.marker_key("x1_p1b", "all", "all", "all", {"choices": R._sha(chf)}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_p1b"}) == "resume": print("resuming an interrupted X1-P1B score", flush=True)
        C = {(c["dataset"], c["split"], c["arm"]): c for c in choices}; rows_out = []
        for ds in P1B_DS:
            sv = _saved8(ds); P, IV, folds = {}, {v: [] for v in POS}, []
            for Sr, S in zip(*sets[ds]):
                ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str); idt = np.asarray(S["test"]["clean"][3]).astype(str)
                for arm in ("C0", "C2", "C7"):
                    c = C[(ds, S["split"], arm)]
                    if c.get("status") != "ok": continue
                    def fn(arm=arm, c=c, S=S, ids_tr=ids_tr):
                        h, tf, vv = fit_c(arm, S, c["C"], ids_tr); mf = X.material_failure(h)
                        if mf: return {}, {"material_failure": mf}
                        return {v: h.predict_proba(S["test"][v][0])[:, 1] for v in ("inside", "outside", "clean")}, {"val": vv, "material_failure": None}
                    meta = {"protocol": R.proto_hash(), "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]), "features": X.hash_arrays(S["trip"], {v: S["val"][v] for v in POS}, {k: S["test"][k][0] for k in S["test"]}),
                            "config": X.hash_arrays(json.loads(json.dumps(c, sort_keys=True, default=str)))}
                    arr, info = ck.run((ds, S["split"], "all", arm), meta, fn)
                    if info.get("material_failure"): continue
                    assert abs((info["val"]["inside"] + info["val"]["outside"]) / 2 - c["val_mean_auroc"]) < 1e-12, ("P1B scoring fit != development fit", ds, arm)
                    for v in POS: P.setdefault((arm, v, "reversed"), []).append(arr[v]); P.setdefault((arm, v, "clean"), []).append(arr["clean"])
                for cn, t in SAVED_C.items():
                    for v in POS:
                        q = sv[(sv.split == S["split"]) & (sv.arm == t) & (sv.position == v)]; qc = sv[(sv.split == S["split"]) & (sv.arm == t) & (sv.position == "clean")]
                        assert (q.image.to_numpy() == idt).all() and (qc.image.to_numpy() == idt).all(), ("saved A8 order", ds, t)
                        P.setdefault((cn, v, "reversed"), []).append(q.p1.to_numpy()); P.setdefault((cn, v, "clean"), []).append(qc.p1.to_numpy())
                for v in POS: IV[v].append(S["test"][v][4])
                folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
            P = {k: p for k, p in P.items() if len(p) == len(folds)}; save_P(f"p1b_{ds}", folds, P, IV); rows_out += p1b_rows(ds, folds, P, IV)
        pd.DataFrame(rows_out).to_csv(RESX1 / "p1b_mechanism.csv", index=False)
        mk.finish({"study": "x1_p1b", "rows": len(rows_out), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-P1B scored (x): {len(rows_out)} rows (results/extensions/x1_followup/p1b_mechanism.csv); units computed {len(ck.computed)}, reused {len(ck.reused)}.")


def p1b_rows(ds, folds, P, IV):
    base = {"study": "x1_p1b", "dataset": ds, "role": "primary dataset" if ds in ("pad", "bcn") else "extension"}; E = Ev(folds, P)
    rows = counts(base, folds) + metric_rows(base, E, folds, P, IV, ("reversed", "clean"))
    for a, b in P1B_PRIMARY:
        if all((x, v, "reversed") in P for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, "worst", "reversed", 5, "primary (k = 5 per dataset)"))
    for a, b in P1B_PRIMARY + [("C7", "C2"), ("C0", "C1"), ("C4", "C3"), ("C6", "C5")]:
        if not all((x, v, "reversed") in P for x in (a, b) for v in POS): continue
        for pos in ("inside", "outside", "interaction"): rows.append(contrast_row(base, E, a, b, pos, "reversed"))
        rows.append(contrast_row(base, E, a, b, "inside", "clean", label=f"{a} - {b} (clean)"))
        for m in ("bacc", "sensitivity", "specificity"): rows.append(contrast_row(base, E, a, b, "worst", "reversed", m=m))
    for a, b in (("C5", "C3"), ("C6", "C4")):                                          # joint: robustness gain minus clean gain, shared draws
        if not all((x, v, t) in P for x in (a, b) for v in POS for t in ("reversed", "clean")): continue
        dw, pw = _d(E, a, "worst", "reversed"); dw0, pw0 = _d(E, b, "worst", "reversed"); dc, pc = _d(E, a, "inside", "clean"); dc0, pc0 = _d(E, b, "inside", "clean")
        iv = X.interval((dw - dw0) - (dc - dc0), 2)
        rows.append({"mark": "x", **base, "family": "joint (k = 2 per dataset)", "contrast": f"({a} - {b} worst reversed) - ({a} - {b} clean)",
                     "label": {"C5": "T3 - T1", "C6": "T4 - T2"}[a], "value": (pw - pw0) - (pc - pc0), "worst_gain": pw - pw0, "clean_gain": pc - pc0,
                     "lo95": iv["lo95"], "hi95": iv["hi95"], "lo_adj": iv["lo"], "hi_adj": iv["hi"], "p": iv["p"], "p_adj": min(1.0, 2 * iv["p"]), "k": 2,
                     "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]})
    return rows


# ------------------------------------------------------------------ X1-P3 (A10) scoring
class X10Feats:
    def __init__(self, ds, p, part):
        t = a10_tag(ds, p, part); self.ix = {n: i for i, n in enumerate(pd.read_csv(PRIVX / f"{t}_names.csv").name.astype(str))}
        self.L = [np.load(PRIVX / "v8" / f"{t}_pd_{v}.npy", mmap_mode="r") for v in ("masked", "ring")]
    def l(self, names): ix = [self.ix[n] for n in names]; return np.concatenate([np.asarray(a[ix], np.float64) for a in self.L], 1)


def _a_heads_plan(ds, v, s, S, choice7):
    import data as Dt, ablate
    plan = [("A1", lambda VFm, BP: ablate.Arm("A1", *tuple(Dt.locked(ds, "A1", v)[0][s]))), ("A3", lambda VFm, BP: ablate.Arm("A3", *tuple(Dt.locked(ds, "A3", v)[0][s]))),
            ("A4", lambda VFm, BP: ablate.Arm("A4", *tuple(Dt.locked(ds, "A4", v)[0][s])))]
    if choice7["A7"] is not None: plan.append(("A7", lambda VFm, BP: X.A7(choice7["A7"]["alpha"], choice7["A7"]["C"], True, VFm.eligible, VFm.leace_map, BP)))
    return plan


def _refs(ds, arm, S, v, ids, saved7, a3):
    ref = a3 if arm == "A3" else saved7.get(arm)
    if ref is None: return None
    return ref[(ref.split == S["split"]) & (ref.position == v) & (ref.test == "reversed")].set_index("image").loc[ids].p1.to_numpy()


def mask_stats(ds):
    import p4
    cfg = p4.setup(ds); nm = json.load(open(PRIVX / f"names_{ds}.json")); rows = []
    for n in nm["test"]:
        m = np.asarray(cfg["M"][n]).astype(bool); pres = n in set(nm["present"]["inside"])
        for p in PERTS:
            q = perturb(m, p).astype(bool); r = {"perturbation": p, "iou": float((m & q).sum() / max((m | q).sum(), 1)), "area_change": float(q.sum() / max(m.sum(), 1) - 1), "valid": mask_valid(q)}
            if pres:
                for v in POS: fp = p4.footprint("disc", (224, 224), cfg["place"](n, v)); r[f"disc_overlap_{v}"] = float(q[fp].mean()); r[f"disc_overlap_{v}_orig"] = float(m[fp].mean())
            rows.append(r)
    T = pd.DataFrame(rows); g = T.groupby("perturbation")
    return g.agg(images=("iou", "size"), iou_mean=("iou", "mean"), iou_min=("iou", "min"), area_change_mean=("area_change", "mean"), area_change_min=("area_change", "min"),
                 area_change_max=("area_change", "max"), invalid=("valid", lambda x: int((~x.astype(bool)).sum())), disc_overlap_inside_mean=("disc_overlap_inside", "mean"),
                 disc_overlap_inside_min=("disc_overlap_inside", "min"), disc_overlap_outside_mean=("disc_overlap_outside", "mean"), disc_overlap_outside_max=("disc_overlap_outside", "max"),
                 disc_inside_below_095=("disc_overlap_inside", lambda x: int((x.dropna() < 0.95).sum())), disc_outside_above_002=("disc_overlap_outside", lambda x: int((x.dropna() > 0.02).sum()))).reset_index()


def a10_score():
    gate("x1_a10_score", EST["a10_score"])
    if not (PRIVX / "a10_extract.done").exists(): sys.exit("refused: A10 features missing (a10_extract)")
    with R.Lock():
        import data as Dt, stages as St, p4
        VFm = Dt.cpu_leace(); from probe import BlockProbe
        mk = R.Marker(R.marker_key("x1_a10", "pad+bcn", "all", "all", {"amendment": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"), "features": (PRIVX / "a10_extract.done").read_text()}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_a10"}) == "resume": print("resuming an interrupted X1-A10 score", flush=True)
        ck = R.Checkpoints("x1_a10", root=PRIVX / "checkpoints"); a7 = R.frozen("a7"); rows, mstats = [], []
        for ds in ("pad", "bcn"):
            D, _ = Dt.LOC[ds](); saved7 = St.accepted_reference_predictions(ds); a3 = saved_a3(ds)
            F = {(p, part): X10Feats(ds, p, part) for p in PERTS for part in ("clean",) + POS}
            ok_all = set.intersection(*[set(F[(p, "clean")].ix) for p in PERTS]); ok_pos = {v: set.intersection(*[set(F[(p, v)].ix) for p in PERTS]) for v in POS}
            P, IV, folds, excl = {}, {v: [] for v in POS}, None, 0
            for v in POS:
                fl = []
                for s, S in enumerate(D[v]):
                    B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; ids = np.asarray(S["test_ids"]).astype(str); pres = np.asarray(S["pres_test"], bool)
                    keep = np.array([(i in ok_all) and ((not pr) or all(i in ok_pos[w] for w in POS)) for i, pr in zip(ids, pres)])   # matched cohort across perturbations and positions
                    excl += int((~keep).sum()) if v == "inside" else 0
                    Bt = [b[ix["test"]] for b in B]; Bc = [b[ix["clean"]] for b in B]; c7 = next(c for c in a7["choices"] if c["dataset"] == ds and c["position"] == v and c["split"] == S["split"])
                    Lrev = {p: np.concatenate([F[(p, "clean")].l([i]) if not pr else F[(p, v)].l([i]) for i, pr in zip(ids[keep], pres[keep])]) for p in PERTS}
                    Lcl = {p: F[(p, "clean")].l(list(ids[keep])) for p in PERTS}
                    def fn(B=B, yy=yy, A=A, tr=tr, Bt=Bt, Bc=Bc, keep=keep, Lrev=Lrev, Lcl=Lcl, S=S, v=v, s=s, c7=c7, ids=ids):
                        out = {}
                        with p4.ref_threads(p4.A7_SCORE_THREADS):
                            for arm, mkh in _a_heads_plan(ds, v, s, S, c7):
                                h = mkh(VFm, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr]); pdisc = h.predict_proba(Bt)[:, 1]; ref = _refs(ds, arm, S, v, ids, saved7, a3)
                                assert ref is not None and np.abs(pdisc - ref).max() < 1e-9, ("X1-A10 head != scored head", ds, arm, v, S["split"])
                                out[f"{arm}|orig|reversed"] = pdisc[keep]; out[f"{arm}|orig|clean"] = h.predict_proba(Bc)[:, 1][keep]
                                for p in PERTS:
                                    out[f"{arm}|{p}|reversed"] = h.predict_proba([b[keep] for b in Bt[:4]] + [Lrev[p]])[:, 1]
                                    out[f"{arm}|{p}|clean"] = h.predict_proba([b[keep] for b in Bc[:4]] + [Lcl[p]])[:, 1]
                        return out, {}
                    meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(B, A, yy, Lrev, Lcl), "split": X.hash_arrays(S["split_ids"], S["y_test"], S["groups_test"], S["pres_test"], ids, keep),
                            "config": X.hash_arrays(json.loads(json.dumps({"c7": c7.get("A7"), "threads": p4.A7_SCORE_THREADS}, default=str)))}
                    arr, _ = ck.run((ds, S["split"], v, "A-heads|masks"), meta, fn)
                    for k, a in arr.items():
                        arm, p, t = k.split("|"); P.setdefault((f"{arm}|{p}", v, t), []).append(a)
                    IV[v].append(pres[keep]); fl.append((S["y_test"][keep], np.asarray(S["groups_test"])[keep]))
                folds = folds or fl
            sv = _saved8(ds)                                                       # mask-independent controls: W-only heads, features not recomputed
            for arm in ("T1", "T4"):
                for v in POS:
                    for t, pos_ in (("reversed", v), ("clean", "clean")):
                        ps = []
                        for s, S in enumerate(D[v]):
                            ids = np.asarray(S["test_ids"]).astype(str); pres = np.asarray(S["pres_test"], bool)
                            keep = np.array([(i in ok_all) and ((not pr) or all(i in ok_pos[w] for w in POS)) for i, pr in zip(ids, pres)])
                            q = sv[(sv.split == S["split"]) & (sv.arm == arm) & (sv.position == pos_)].set_index("image").loc[ids[keep]].p1.to_numpy(); ps.append(q)
                        for p in ("orig",) + PERTS: P[(f"{arm}|{p}", v, t)] = ps
            P = {k: p for k, p in P.items() if len(p) == len(folds)}; save_P(f"a10_{ds}", folds, P, IV, {"excluded_test_images": excl})
            rows += a10_rows(ds, folds, P, IV, excl); ms = mask_stats(ds); ms.insert(0, "dataset", ds); mstats.append(ms)
        RESX1.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(RESX1 / "a10_masks.csv", index=False); pd.concat(mstats).to_csv(RESX1 / "a10_mask_stats.csv", index=False)
        mk.finish({"study": "x1_a10", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-A10 scored (x): {len(rows)} rows (a10_masks.csv, a10_mask_stats.csv); every refit head reproduced its scored predictions (< 1e-9); T1 / T4 controls identical by construction.")


def a10_rows(ds, folds, P, IV, excl):
    base = {"study": "x1_a10", "dataset": ds}; E = Ev(folds, P); rows = counts({**base, "excluded_test_images": excl}, folds)
    rows += metric_rows(base, E, folds, P, IV, ("reversed", "clean"))
    for arm in ("A1", "A3", "A4", "A7"):
        if (f"{arm}|orig", "inside", "reversed") not in P: continue
        for p in PERTS:
            fam = p in FAMILY_PERTS
            rows.append(contrast_row(base, E, f"{arm}|{p}", f"{arm}|orig", "worst", "reversed", 16 if fam else 1, "frozen (k = 16 per dataset)" if fam else "descriptive"))
            for pos, t in (("inside", "reversed"), ("outside", "reversed"), ("inside", "clean")): rows.append(contrast_row(base, E, f"{arm}|{p}", f"{arm}|orig", pos, t))
            rows.append(contrast_row(base, E, f"{arm}|{p}", f"{arm}|orig", "worst", "reversed", m="bacc"))
    for arm in ("T1", "T4"):                                                            # identity check of the mask-independent controls
        for p in PERTS: assert all(np.array_equal(a, b) for a, b in zip(P[(f"{arm}|{p}", "inside", "reversed")], P[(f"{arm}|orig", "inside", "reversed")]))
    return rows


# ------------------------------------------------------------------ shared: frozen A- / T-heads on new render variants (A9, A11)
class TagFeats:
    """W (pdfeat npz, 4 blocks) and lesion (v8feats masked || ring) features of one render tag, by image name."""
    def __init__(self, cfg, tag, root=None, names_csv=None):
        root = root or PRIVX; z = np.load(root / "pd" / f"{tag}.npz"); kp = {str(k): i for i, k in enumerate(z["keys"])}; self.F = z["F"]
        nm = list(pd.read_csv(names_csv or (root / f"{tag}_names.csv")).name.astype(str)); self.wi = {n: kp[str(cfg["wkey"](n))] for n in nm}; self.li = {n: i for i, n in enumerate(nm)}
        self.L = [np.load(root / "v8" / f"{tag}_pd_{v}.npy", mmap_mode="r") for v in ("masked", "ring")]
    def w(self, names): F = self.F[[self.wi[n] for n in names]].astype(np.float64); return [F[:, j] for j in range(4)]
    def l(self, names): ix = [self.li[n] for n in names]; return np.concatenate([np.asarray(a[ix], np.float64) for a in self.L], 1)


def score_variants(ds, getters, elig, ck, study, a_arms=("A1", "A3", "A4", "A7"), t_arms=("T1", "T2", "T3", "T4"), cross=False):
    """getters: {label: f(names, v) -> (4 W blocks, lesion block)} for disc-present rows.  elig: names eligible for every label.  Ineligible
    present rows are dropped for every label and arm.  cross=False: the head trained at v sees label at v; cross=True (A11): every head sees
    every label (labels are position-free).  Returns folds, P[(arm, v, label)], IV, n_excluded."""
    import data as Dt, stages as St, p4
    VFm = Dt.cpu_leace(); from probe import BlockProbe
    D, _ = Dt.LOC[ds](); saved7 = St.accepted_reference_predictions(ds); a3 = saved_a3(ds); a7 = R.frozen("a7"); a8 = R.frozen("a8"); P, IV, folds, excl, IDS = {}, {v: [] for v in POS}, None, 0, {}
    for v in POS:
        fl = []
        for s, S in enumerate(D[v]):
            B, yy, ix, A = S["B"], S["yy"], S["ix"], S["A"]; tr = ix["train"]; ids = np.asarray(S["test_ids"]).astype(str); pres = np.asarray(S["pres_test"], bool)
            keep = ~pres | np.array([i in elig for i in ids]); excl += int((~keep).sum()) if v == "inside" else 0
            Bt = [b[ix["test"]][keep] for b in B]; Bc = [b[ix["clean"]][keep] for b in B]; pk = pres[keep]; pn = list(ids[keep][pk])
            vb = {lab: g(pn, v) for lab, g in getters.items()}; c7 = next(c for c in a7["choices"] if c["dataset"] == ds and c["position"] == v and c["split"] == S["split"])
            Bfull = [b[ix["test"]] for b in B]; So = D["outside" if v == "inside" else "inside"][s]
            assert (np.asarray(So["test_ids"]).astype(str) == ids).all(); Bother = [b[So["ix"]["test"]][keep] for b in So["B"]]
            def fn(B=B, yy=yy, A=A, tr=tr, Bt=Bt, Bc=Bc, pk=pk, vb=vb, S=S, v=v, s=s, c7=c7, ids=ids, Bfull=Bfull, Bother=Bother):
                out = {}
                with p4.ref_threads(p4.A7_SCORE_THREADS):
                    for arm, mkh in _a_heads_plan(ds, v, s, S, c7):
                        if arm not in a_arms: continue
                        h = mkh(VFm, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr]); ref = _refs(ds, arm, S, v, ids, saved7, a3)
                        assert ref is not None and np.abs(h.predict_proba(Bfull)[:, 1] - ref).max() < 1e-9, (f"{study} head != scored head", ds, arm, v, S["split"])
                        out[f"{arm}|disc"] = h.predict_proba(Bt)[:, 1]; out[f"{arm}|clean"] = h.predict_proba(Bc)[:, 1]
                        if cross:                                                     # A11: the same head on the other position's registered render
                            out[f"{arm}|L{100 if v == 'inside' else 0}"] = out[f"{arm}|disc"]; out[f"{arm}|L{0 if v == 'inside' else 100}"] = h.predict_proba(Bother)[:, 1]
                        for lab, (w4, l1) in vb.items(): out[f"{arm}|{lab}"] = h.predict_proba(p4.variant_blocks(Bt, pk, w4 + [l1]))[:, 1]
                return out, {}
            meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(B, A, yy, vb), "split": X.hash_arrays(S["split_ids"], S["y_test"], S["groups_test"], S["pres_test"], ids, keep),
                    "config": X.hash_arrays(json.loads(json.dumps({"c7": c7.get("A7"), "arms": list(a_arms), "threads": p4.A7_SCORE_THREADS, "cross": cross}, default=str)))}
            arr, _ = ck.run((ds, S["split"], v, "A-heads"), meta, fn)
            for k, a in arr.items(): arm, lab = k.split("|", 1); P.setdefault((arm, v, lab), []).append(a)
            IV[v].append(pk); fl.append((S["y_test"][keep], np.asarray(S["groups_test"])[keep])); IDS.setdefault(v, []).append(ids[keep])
        folds = folds or fl
    C8 = {(c["split"], c["arm"]): c for c in a8["choices"] if c.get("dataset") == ds and "arm" in c}; sv = _saved8(ds)
    for s, S8 in enumerate(St.a8_sets(ds)):
        Sd = D["inside"][s]; ids = np.asarray(Sd["test_ids"]).astype(str); pres = np.asarray(Sd["pres_test"], bool); keep = ~pres | np.array([i in elig for i in ids])
        ids8 = np.asarray(S8["test"]["clean"][3]).astype(str); o = pd.Series(np.arange(len(ids8)), index=ids8).loc[ids[keep]].to_numpy(); pk = pres[keep]; pn = list(ids[keep][pk])
        vb = {(lab, v): g(pn, v)[0] for lab, g in getters.items() for v in POS}
        def fn8(S8=S8, o=o, pk=pk, vb=vb):
            out = {}
            for arm in t_arms:
                c = C8.get((S8["split"], arm))
                if c is None or c.get("status") != "ok": continue
                h, tf, _ = St.fit8(arm, S8, c["C"], c["lambda"])
                for v in POS:
                    ref = sv[(sv.split == S8["split"]) & (sv.arm == arm) & (sv.position == v)].p1.to_numpy(); pd_ = h.predict_proba(tf(S8["test"][v][0]))[:, 1]
                    assert np.abs(pd_ - ref).max() < 1e-9, (f"{study} T-head != scored", ds, arm, v, S8["split"])
                    out[f"{arm}|{v}|disc"] = pd_[o]
                cl = [b[o] for b in S8["test"]["clean"][0]]; out[f"{arm}|clean"] = h.predict_proba(tf(cl))[:, 1]
                for (lab, v), w4 in vb.items(): out[f"{arm}|{v}|{lab}"] = h.predict_proba(tf(p4.variant_blocks(cl, pk, w4)))[:, 1]
            return out, {}
        meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(S8["trip"], {k: S8["test"][k][0] for k in S8["test"]}, {f"{a}|{b}": w for (a, b), w in vb.items()}),
                "split": X.hash_arrays([S8["test"][k][1:] for k in ("inside", "outside", "clean")], o), "config": X.hash_arrays(json.loads(json.dumps({k: C8.get((S8["split"], k)) for k in t_arms}, default=str)))}
        arr, _ = ck.run((ds, S8["split"], "both", "T-heads"), meta, fn8)
        for k, a in arr.items():
            parts = k.split("|")
            if len(parts) == 2: [P.setdefault((parts[0], v, "clean"), []).append(a) for v in POS]
            else: P.setdefault((parts[0], parts[1], parts[2]), []).append(a)
    if cross:                                                                         # A11 endpoints: level 1 = registered inside disc, level 0 = registered outside disc
        for arm in t_arms:
            for hv in POS:
                if (arm, "inside", "disc") in P: P[(arm, hv, "L100")] = P[(arm, "inside", "disc")]; P[(arm, hv, "L0")] = P[(arm, "outside", "disc")]
    assert all((a == b).all() for a, b in zip(IDS["inside"], IDS["outside"])), "test rows differ between positions"
    P = {k: p for k, p in P.items() if p is not None and len(p) == len(folds)}
    return folds, P, IV, excl, IDS["inside"]


# ------------------------------------------------------------------ X1-P2 (A9): instances, assignment, renders, extraction (Addendum A)
A9_KINDS = ("hair", "neut")


def a9_instances():
    """Label-free.  Eligible donors -> 224-grid instance mask (27 x 27, lesion-free) and the donor's native RGB / native box."""
    from PIL import Image
    T = pd.read_csv(PRIVX / "a9_donors.csv"); T = T[T.eligible]; out = {}
    for r in T.itertuples():
        hm = np.asarray(Image.open(DON / "hair_mask" / f"{r.donor}.png").convert("L")) > 127
        G = Image.open(ISIC18_GT / f"{r.donor}_segmentation.png").convert("L").resize((hm.shape[1], hm.shape[0]), Image.NEAREST); les = np.asarray(G) > 127
        inst = donor_instance(_grid(hm.astype(np.uint8) * 255) > 127, _grid(les.astype(np.uint8) * 255) > 127)
        assert inst is not None and (inst[0], inst[1]) == (r.win_y, r.win_x), ("instance not reproducible", r.donor)
        from scipy import ndimage
        ld = ndimage.binary_dilation(_grid(les.astype(np.uint8) * 255) > 127, iterations=2)[inst[0]:inst[0] + D224, inst[1]:inst[1] + D224]
        assert not (inst[2] & ld).any(), ("instance meets the donor lesion", r.donor)           # no donor lesion tissue transferred
        H, W = hm.shape; y0, x0 = inst[0] * H / 224, inst[1] * W / 224; box = (int(round(y0)), int(round(x0)), int(round(y0 + D224 * H / 224)), int(round(x0 + D224 * W / 224)))
        rgb = np.asarray(Image.open(DON / "dermoscopic_image" / f"{r.donor}.png").convert("RGB"))[box[0]:box[2], box[1]:box[3]]
        out[r.donor] = {"m": inst[2], "rgb": rgb, "box": box}
    return out


def rbox(shape, xy):
    """Recipient native box of the registered disc's 224-grid box (top-left xy, side 27), as render_disc / P27.render."""
    H, W = shape[:2]; x, y = xy; sx, sy = W / 224, H / 224; h, w = int(round(D224 * sy)), int(round(D224 * sx)); r0, c0 = int(round(y * sy)), int(round(x * sx))
    return r0, c0, min(r0 + h, H), min(c0 + w, W)                                     # fixed native size: the same instance pixels at both positions


def paste(a, xy, inst, kind):
    """Transfer exactly the instance pixels: hair = donor RGB (bilinear to the recipient window), neut = MEAN_RGB; opacity 1."""
    from PIL import Image
    import p4
    b = rbox(a.shape, xy); h, w = b[2] - b[0], b[3] - b[1]; out = np.array(a, copy=True)
    m = np.asarray(Image.fromarray(inst["m"].astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
    src = np.asarray(Image.fromarray(inst["rgb"]).resize((w, h), Image.BILINEAR)) if kind == "hair" else np.broadcast_to(np.array(p4.MEAN_RGB, np.uint8), (h, w, 3))
    win = out[b[0]:b[2], b[1]:b[3]]; win[m] = src[m]; return out


def a9_assign(cfg, nm, inst):
    """Deterministic donor per recipient (sha1(recipient + donor) order; first meeting both position rules on the 224 grid)."""
    rows = []
    for n in nm["present"]["inside"]:
        L = np.asarray(cfg["M"][n]).astype(bool); pick = None
        for d in sorted(inst, key=lambda d: sha1(n + d)):
            m = inst[d]["m"]; fr = {}
            for v in POS:
                x, y = cfg["place"](n, v); W_ = L[y:y + D224, x:x + D224]
                fr[v] = float((m[:W_.shape[0], :W_.shape[1]] & W_).sum() / m.sum()) if W_.shape == m.shape else -1.0
            if fr["inside"] >= 0.95 and 0 <= fr["outside"] <= 0.02: pick = (d, fr); break
        rows.append({"recipient": n, "donor": pick[0] if pick else None, "in_frac": pick[1]["inside"] if pick else None, "out_frac": pick[1]["outside"] if pick else None})
    return pd.DataFrame(rows)


def a9_extract():
    """GPU lane, label-free: assignment, pixel audit, renders on the fly, W (pdfeat) and lesion (v8feats, original masks) features."""
    gate("x1_a9_extract", EST["a9_extract"])
    with R.Lock():
        sys.path[:0] = [str(R.ROOT / "scripts/replication/final"), str(R.ROOT / "scripts/replication/v8"), str(R.ROOT / "scripts/replication/v7l_p1")]
        import pdfeat, v8feats as VF, p4
        R.gpu_lane_start(); cfg = p4.setup("bcn"); nm = json.load(open(PRIVX / "names_bcn.json")); inst = a9_instances()
        A = a9_assign(cfg, nm, inst); A.to_csv(PRIVX / "a9_assign.csv", index=False); ok = A[A.donor.notna()]; cov = len(ok) / len(A)
        agg = {"recipients_disc_present_test": len(A), "assigned": len(ok), "coverage": cov, "donors_eligible": len(inst), "donors_used": int(ok.donor.nunique()),
               "recipients_per_donor_median": float(ok.donor.value_counts().median()) if len(ok) else None, "recipients_per_donor_max": int(ok.donor.value_counts().max()) if len(ok) else None,
               "instance_hair_px_median": float(np.median([inst[d]["m"].sum() for d in ok.donor])) if len(ok) else None}
        json.dump(agg, open(RESX1 / "a9_assignment.json", "w"), indent=1)
        if cov < 0.5: status(f"A9 STOPPED (registered rule): coverage {cov:.3f} < 0.50 ({agg})"); sys.exit("A9 stopped: coverage")
        dmap = dict(zip(ok.recipient, ok.donor)); names = list(ok.recipient); audit = []
        for n in names[:60]:
            a = cfg["src"](n); d = dmap[n]
            for k in A9_KINDS:
                for v in POS:
                    r_ = paste(a, cfg["place"](n, v), inst[d], k); ch = (r_ != a).any(2); b = rbox(a.shape, cfg["place"](n, v)); fp = np.zeros(ch.shape, bool); fp[b[0]:b[2], b[1]:b[3]] = True
                    audit.append({"kind": k, "position": v, "changed_px": int(ch.sum()), "outside_window": int((ch & ~fp).sum())})
            e = {"m": np.zeros_like(inst[d]["m"]), "rgb": inst[d]["rgb"]}; assert (paste(a, cfg["place"](n, "inside"), e, "hair") == a).all(), "no-change render differs"
        Au = pd.DataFrame(audit); assert (Au.outside_window == 0).all(), "A9 render audit: change outside the window"
        Au.groupby(["kind", "position"]).agg(images=("changed_px", "size"), changed_px=("changed_px", "mean"), outside=("outside_window", "sum")).reset_index().to_csv(RESX1 / "a9_render_audit.csv", index=False)
        pdfeat.OUT = PRIVX / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); VF.OUT = PRIVX / "v8"; VF.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders
        keys = [cfg["wkey"](n) for n in names]; byk = dict(zip(keys, names)); lds = {}
        for k in A9_KINDS:
            for v in POS: lds[f"x9_bcn_{k}_{v}"] = (lambda n, k=k, v=v: paste(cfg["src"](n), cfg["place"](n, v), inst[dmap[n]], k))
        pdfeat.loaders = lambda name: (keys, (lambda kk, f=lds[name]: f(byk[kk]))) if name in lds else orig(name)
        for tag, ld in lds.items():
            pd.DataFrame({"name": names}).to_csv(PRIVX / f"{tag}_names.csv", index=False); pdfeat.run(tag)
            VF.run(None, "pd", ["masked", "ring"], names=names, loader=ld, M=cfg["M"], tag=tag); print("X9_DONE", tag, len(names), flush=True)
        manifest_add({"stage": "x1 a9_extract", "files": R.file_hashes(sorted((PRIVX / "pd").glob("x9_*.npz")) + sorted((PRIVX / "v8").glob("x9_*.npy")))})
        (PRIVX / "a9_extract.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        status(f"A9 extraction (GPU lane, label-free): {agg}; render audit 0 changed pixels outside the window; no-change render identical; W + lesion features (private).")


def a9_score():
    gate("x1_a9_score", EST["a9_score"])
    if not (PRIVX / "a9_extract.done").exists(): sys.exit("refused: A9 features missing")
    with R.Lock():
        import p4
        cfg = p4.setup("bcn"); A = pd.read_csv(PRIVX / "a9_assign.csv"); ok = A[A.donor.notna()]; elig = set(ok.recipient); dmap = dict(zip(ok.recipient, ok.donor))
        F = {(k, v): TagFeats(cfg, f"x9_bcn_{k}_{v}") for k in A9_KINDS for v in POS}
        getters = {k: (lambda names, v, k=k: (F[(k, v)].w(names), F[(k, v)].l(names))) for k in A9_KINDS}
        mk = R.Marker(R.marker_key("x1_a9", "bcn", "all", "all", {"amendment": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"), "features": (PRIVX / "a9_extract.done").read_text()}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_a9"}) == "resume": print("resuming an interrupted X1-A9 score", flush=True)
        ck = R.Checkpoints("x1_a9", root=PRIVX / "checkpoints"); folds, P, IV, excl, ids = score_variants("bcn", getters, elig, ck, "x1_a9")
        don = [np.array([dmap.get(i, "") for i in f]) for f in ids]
        save_P("a9_bcn", folds, P, IV, {"excluded_test_images": excl}); np.savez_compressed(PRIVX / "preds_a9_bcn_donors.npz", **{f"f{j}": d for j, d in enumerate(don)})
        rows = a9_rows(folds, P, IV, excl, don)
        pd.DataFrame(rows).to_csv(RESX1 / "a9_real_artifact.csv", index=False)
        mk.finish({"study": "x1_a9", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-A9 scored (x): {len(rows)} rows (a9_real_artifact.csv); refit heads reproduced their scored predictions (< 1e-9); {excl} disc-present test rows without a donor excluded.")


A9_PRIMARY = [("A3", "A1"), ("A4", "A1"), ("A7", "A1"), ("T2", "T1"), ("T3", "T1"), ("T4", "T2"), ("T4", "A4")]


def _split_auc(folds, P, key, keep=None):
    from sklearn.metrics import roc_auc_score
    vals = []
    for j, (y, g) in enumerate(folds):
        k = np.ones(len(y), bool) if keep is None else keep[j]; p = np.asarray(P[key][j])[k]; vals.append(roc_auc_score(np.asarray(y)[k], p))
    return float(np.mean(vals))


def a9_rows(folds, P, IV, excl, don):
    base = {"study": "x1_a9", "dataset": "bcn"}; E = Ev(folds, P); rows = counts({**base, "excluded_test_images": excl}, folds)
    rows += metric_rows(base, E, folds, P, IV, ("hair", "neut", "disc", "clean"))
    for a, b in A9_PRIMARY:                                                         # frozen family k = 8 (Addendum A; 7 contrasts listed)
        if all((x, v, "hair") in P for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, "worst", "hair", 8, "primary (k = 8, as frozen)"))
    arms = sorted({k[0] for k in P})
    for a in arms:
        for t2 in ("neut", "disc", "clean"):
            if all((a, v, t) in P for v in POS for t in ("hair", t2)):
                for pos in ("inside", "outside", "worst"): rows.append(_within(base, E, a, pos, "hair", t2))
        if all((a, v, "hair") in P for v in POS):
            d_, p_ = _d(E, a, "interaction", "hair"); iv = X.interval(d_)
            rows.append({"mark": "x", **base, "family": "descriptive", "contrast": f"{a}: outside - inside (hair)", "a": a, "position": "interaction", "metric": "auroc", "value": p_,
                         "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"], "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]})
    for a, b in A9_PRIMARY:                                                         # donor-block sensitivity (10 blocks, sha1(donor) mod 10)
        if not all((x, v, "hair") in P for x in (a, b) for v in POS): continue
        vals = []
        for blk in range(10):
            keep = [np.array([(d == "") or (int(sha1(d), 16) % 10 != blk) for d in f]) for f in don]
            w = lambda x: min(_split_auc(folds, P, (x, v, "hair"), keep) for v in POS); vals.append(w(a) - w(b))
        rows.append({"mark": "x", **base, "kind": "donor-block leave-one-out", "contrast": f"{a} - {b}", "position": "worst", "test": "hair", "min": min(vals), "max": max(vals)})
    rows += donor_cluster(base, folds, P, IV, don)
    dc = pd.Series(np.concatenate(don)); dc = dc[dc != ""].value_counts()
    rows.append({"mark": "x", **base, "kind": "donors", "donors_used": int(len(dc)), "recipients_per_donor_median": float(dc.median()), "recipients_per_donor_max": int(dc.max())})
    return rows


def _within(base, E, a, pos, t1, t2):
    d1, p1 = _d(E, a, pos, t1); d2, p2 = _d(E, a, pos, t2); iv = X.interval(d1 - d2)
    return {"mark": "x", **base, "family": "descriptive", "contrast": f"{a}: {t1} - {t2}", "a": a, "position": pos, "metric": "auroc", "value": p1 - p2,
            "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"], "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]}


def donor_cluster(base, folds, P, IV, don, B=10000):
    """Clean -> hair shift (mean p change) and decision flips at 0.5 by class on the intervened rows, donor-cluster bootstrap."""
    rows = []; y = np.concatenate([f[0] for f in folds]); d = np.concatenate(don)
    for a in sorted({k[0] for k in P}):
        for v in POS:
            if (a, v, "hair") not in P or (a, v, "clean") not in P: continue
            iv = np.concatenate(IV[v]); pc = np.concatenate(P[(a, v, "clean")]); ph = np.concatenate(P[(a, v, "hair")])
            for c in (0, 1):
                m = iv & (y == c); sh = (ph - pc)[m]; fl = ((ph >= 0.5) != (pc >= 0.5))[m]; dd = d[m]; u, inv = np.unique(dd, return_inverse=True)
                S1 = np.bincount(inv, sh); S2 = np.bincount(inv, fl.astype(float)); Nn = np.bincount(inv).astype(float)
                rng = np.random.default_rng(X.SEED if hasattr(X, "SEED") else 20261215); W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(float)
                bs = (W @ S1) / (W @ Nn); bf = (W @ S2) / (W @ Nn)
                rows.append({"mark": "x", **base, "kind": "clean -> hair shift (donor-cluster bootstrap)", "arm": a, "position": v, "class": c, "n_rows": int(m.sum()), "n_donors": len(u),
                             "mean_shift": float(sh.mean()), "shift_lo95": float(np.quantile(bs, 0.025)), "shift_hi95": float(np.quantile(bs, 0.975)),
                             "flip_rate": float(fl.mean()), "flip_lo95": float(np.quantile(bf, 0.025)), "flip_hi95": float(np.quantile(bf, 0.975))})
    return rows


# ------------------------------------------------------------------ X1-P4 (A11): intermediate overlap
LEVELS = (0, 25, 50, 75, 100); MID = (25, 50, 75); TOL = 0.05


def _kernel():
    import p4
    K = p4.footprint("disc", (224, 224), (0, 0))[:D224, :D224]; assert p4.footprint("disc", (224, 224), (0, 0)).sum() == K.sum(); return K


def a11_place():
    """CPU, label-free: overlap of the registered endpoints and the geometry-only placements for 0.25 / 0.5 / 0.75."""
    gate("x1_a11_place", EST["a11_place"])
    with R.Lock(): _a11_place()


def _a11_place():
    if True:
        import p4
        from scipy.signal import correlate2d
        K = _kernel().astype(float); ks = K.sum(); rr, cc = np.where(K > 0); rows = []
        for ds in ("pad", "bcn"):
            cfg = p4.setup(ds); nm = json.load(open(PRIVX / f"names_{ds}.json"))
            for n in nm["present"]["inside"]:
                M = np.asarray(cfg["M"][n]).astype(float); O = correlate2d(M, K, mode="valid") / ks      # O[y, x] = overlap of the disc with top-left (x, y)
                ys, xs = np.mgrid[0:O.shape[0], 0:O.shape[1]]
                ok = (ys + rr.min() >= 1) & (xs + cc.min() >= 1) & (ys + rr.max() <= 222) & (xs + cc.max() <= 222)
                xi, yi = map(int, cfg["place"](n, "inside")); xo, yo = map(int, cfg["place"](n, "outside"))
                assert (xi, yi) == tuple(cfg["place"](n, "inside")) and (xo, yo) == tuple(cfg["place"](n, "outside")), ("non-integer registered placement", ds, n)
                r = {"dataset": ds, "image": n, "ov_0": float(O[yo, xo]), "ov_100": float(O[yi, xi]), "x_0": int(xo), "y_0": int(yo), "x_100": int(xi), "y_100": int(yi)}
                dist = np.hypot(xs - xi, ys - yi)
                for t in MID:
                    key = np.where(ok, np.abs(O - t / 100), np.inf)
                    cand = np.lexsort((xs.ravel(), ys.ravel(), dist.ravel(), np.round(key.ravel(), 12)))[0]; y_, x_ = np.unravel_index(cand, O.shape)
                    r.update({f"x_{t}": int(x_), f"y_{t}": int(y_), f"ov_{t}": float(O[y_, x_])})
                r["eligible"] = bool(r["ov_0"] <= 0.02 and r["ov_100"] >= 0.95 and all(abs(r[f"ov_{t}"] - t / 100) <= TOL for t in MID))
                rows.append(r)
        T = pd.DataFrame(rows); T.to_csv(PRIVX / "a11_place.csv", index=False)
        agg = T.groupby("dataset").agg(present=("image", "size"), eligible=("eligible", "sum"), **{f"ov_{t}_median": (f"ov_{t}", "median") for t in LEVELS},
                                        **{f"ov_{t}_min": (f"ov_{t}", "min") for t in LEVELS}, **{f"ov_{t}_max": (f"ov_{t}", "max") for t in LEVELS}).reset_index()
        agg["coverage"] = agg.eligible / agg.present; RESX1.mkdir(parents=True, exist_ok=True); agg.to_csv(RESX1 / "a11_overlap_distribution.csv", index=False)
        status(f"A11 placement (label-free): {agg[['dataset', 'present', 'eligible', 'coverage']].to_dict('records')}")
        for r in agg.itertuples():
            if r.coverage < 0.5: status(f"A11 {r.dataset} STOPPED (registered rule): coverage {r.coverage:.3f} < 0.50")


def a11_extract():
    """GPU lane, label-free: disc and neutral renders at 0.25 / 0.5 / 0.75 (P27 geometry), W + lesion features (original masks)."""
    gate("x1_a11_extract", EST["a11_extract"])
    with R.Lock():
        sys.path[:0] = [str(R.ROOT / "scripts/replication/final"), str(R.ROOT / "scripts/replication/v8"), str(R.ROOT / "scripts/replication/v7l_p1")]
        import pdfeat, v8feats as VF, p4
        R.gpu_lane_start()
        if not (PRIVX / "a11_place.csv").exists(): _a11_place()                       # label-free geometry, run inside the GPU lane's lock
        T = pd.read_csv(PRIVX / "a11_place.csv"); cov = T.groupby("dataset").eligible.mean().to_dict(); log = []
        pdfeat.OUT = PRIVX / "pd"; pdfeat.OUT.mkdir(parents=True, exist_ok=True); VF.OUT = PRIVX / "v8"; VF.OUT.mkdir(parents=True, exist_ok=True); orig = pdfeat.loaders; lds, keysd = {}, {}
        for ds in ("pad", "bcn"):
            if cov.get(ds, 0) < 0.5: continue
            cfg = p4.setup(ds); E = T[(T.dataset == ds) & T.eligible].set_index("image"); names = list(E.index)
            for n in names[:20]:                                                     # endpoint geometry = registered renders
                for v, t in (("inside", 100), ("outside", 0)): assert tuple(map(int, cfg["place"](n, v))) == (int(E.loc[n, f"x_{t}"]), int(E.loc[n, f"y_{t}"])), ("endpoint != registered placement", ds, n, v)
            for kind, fill in (("disc", (0, 0, 0)), ("neut", p4.MEAN_RGB)):
                for t in MID:
                    tag = f"x11_{ds}_{kind}_{t}"; xy = {n: (int(E.loc[n, f"x_{t}"]), int(E.loc[n, f"y_{t}"])) for n in names}
                    lds[tag] = (lambda n, cfg=cfg, xy=xy, fill=fill: p4.render_disc(cfg["src"](n), xy[n], fill)); keysd[tag] = (cfg, names)
                    pd.DataFrame({"name": names}).to_csv(PRIVX / f"{tag}_names.csv", index=False)
        def ldr(name):
            if name not in lds: return orig(name)
            cfg, names = keysd[name]; keys = [cfg["wkey"](n) for n in names]; byk = dict(zip(keys, names)); return keys, (lambda k, f=lds[name]: f(byk[k]))
        pdfeat.loaders = ldr
        for tag in lds:
            cfg, names = keysd[tag]; pdfeat.run(tag); VF.run(None, "pd", ["masked", "ring"], names=names, loader=lds[tag], M=cfg["M"], tag=tag)
            log.append({"tag": tag, "images": len(names)}); print("X11_DONE", tag, len(names), flush=True)
        pd.DataFrame(log).to_csv(RESX1 / "a11_extraction_log.csv", index=False)
        manifest_add({"stage": "x1 a11_extract", "files": R.file_hashes(sorted((PRIVX / "pd").glob("x11_*.npz")) + sorted((PRIVX / "v8").glob("x11_*.npy")))})
        (PRIVX / "a11_extract.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        status(f"A11 extraction (GPU lane, label-free): {log}")


A11_FAMILY = [("A4", "A1"), ("A7", "A1"), ("T3", "T1"), ("T4", "T2")]


def a11_score():
    gate("x1_a11_score", EST["a11_score"])
    if not (PRIVX / "a11_extract.done").exists(): sys.exit("refused: A11 features missing")
    with R.Lock():
        import p4
        T = pd.read_csv(PRIVX / "a11_place.csv"); rows = []
        mk = R.Marker(R.marker_key("x1_a11", "pad+bcn", "all", "all", {"amendment": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"), "features": (PRIVX / "a11_extract.done").read_text()}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_a11"}) == "resume": print("resuming an interrupted X1-A11 score", flush=True)
        ck = R.Checkpoints("x1_a11", root=PRIVX / "checkpoints")
        for ds in ("pad", "bcn"):
            E = T[(T.dataset == ds) & T.eligible]
            if len(E) / max((T.dataset == ds).sum(), 1) < 0.5: rows.append({"mark": "x", "study": "x1_a11", "dataset": ds, "status": "stopped: coverage < 0.50"}); continue
            cfg = p4.setup(ds); elig = set(E.image); p4r = R.PRIV / "p4"; ptag = cfg["tag"]
            F = {(k, t): TagFeats(cfg, f"x11_{ds}_{k}_{t}") for k in ("disc", "neut") for t in MID}
            NE = {v: TagFeats(cfg, f"{ptag}_neutral_{v}", root=p4r, names_csv=p4r / f"{ptag}_names.csv") for v in POS}
            getters = {f"{'L' if k == 'disc' else 'N'}{t}": (lambda names, v, k=k, t=t: (F[(k, t)].w(names), F[(k, t)].l(names))) for k in ("disc", "neut") for t in MID}
            getters["N0"] = lambda names, v: (NE["outside"].w(names), NE["outside"].l(names)); getters["N100"] = lambda names, v: (NE["inside"].w(names), NE["inside"].l(names))
            folds, P, IV, excl, ids = score_variants(ds, getters, elig, ck, "x1_a11", cross=True)
            save_P(f"a11_{ds}", folds, P, IV, {"excluded_test_images": excl}); rows += a11_rows(ds, folds, P, IV, excl)
        pd.DataFrame(rows).to_csv(RESX1 / "a11_overlap.csv", index=False)
        mk.finish({"study": "x1_a11", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-A11 scored (x): {len(rows)} rows (a11_overlap.csv); refit heads reproduced their scored predictions (< 1e-9).")


def a11_rows(ds, folds, P, IV, excl):
    base = {"study": "x1_a11", "dataset": ds}; E = Ev(folds, P); rows = counts({**base, "excluded_test_images": excl}, folds)
    tests = [f"L{t}" for t in LEVELS] + [f"N{t}" for t in LEVELS] + ["clean"]
    for a in sorted({k[0] for k in P}):
        for hv in POS:
            for t in tests:
                if (a, hv, t) not in P: continue
                r = {"mark": "x", **base, "kind": "arm", "arm": a, "head": hv, "test": t}
                for m in X.BIN_METRICS:
                    d, pt = _d(E, a, hv, t, m); iv = X.interval(d); r.update({m: pt, f"{m}_lo95": iv["lo95"], f"{m}_hi95": iv["hi95"]})
                rows.append(r)
            for t in tests[:-1]:
                if (a, hv, t) in P and (a, hv, "clean") in P:
                    pc = np.concatenate(P[(a, hv, "clean")]); pv = np.concatenate(P[(a, hv, t)]); iv_ = np.concatenate(IV[hv]); y = np.concatenate([f[0] for f in folds])
                    rows += [{"mark": "x", **r_} for r_ in X.sensitivity_rows(pc, pv, y, iv_, **base, kind=f"clean -> {t} shift", arm=a, test=t, position=hv)]
    def dd(a, hv="inside", lev=("L0", "L100")):
        d0, p0 = _d(E, a, hv, lev[0]); d1, p1 = _d(E, a, hv, lev[1]); return d0 - d1, p0 - p1
    for a, b in A11_FAMILY:
        if not all((x, "inside", l) in P for x in (a, b) for l in ("L0", "L100")): continue
        da, pa = dd(a); db, pb = dd(b); iv = X.interval(da - db, 4)
        rows.append({"mark": "x", **base, "family": "frozen (k = 4 per dataset)", "contrast": f"[AUROC(0) - AUROC(1)] {a} - {b} (inside-trained / shared heads)", "a": a, "b": b,
                     "value": pa - pb, "a_value": pa, "b_value": pb, "lo95": iv["lo95"], "hi95": iv["hi95"], "lo_adj": iv["lo"], "hi_adj": iv["hi"], "p": iv["p"],
                     "p_adj": min(1.0, 4 * iv["p"]), "k": 4, "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]})
    for a in sorted({k[0] for k in P}):                                               # descriptive: degradation profile and outside-trained heads
        for hv in POS:
            if all((a, hv, l) in P for l in ("L0", "L100")):
                d_, p_ = dd(a, hv); iv = X.interval(d_)
                rows.append({"mark": "x", **base, "family": "descriptive", "contrast": f"{a} ({hv} head): AUROC(0) - AUROC(1)", "value": p_, "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"]})
    return rows


# ------------------------------------------------------------------ X1-P6 cross-encoder generalisation (Addendum B)
P6 = PRIVX / "p6"; P6_VIEWS = ("whole", "masked"); P6_TOL = 2e-3
P6_CELLS = [("pad", "dino"), ("pad", "r34"), ("pad", "dfz"), ("bcn", "dl"), ("bcn", "dfz"), ("bcn", "dino"), ("bcn", "r34")]
P6_NAME = {"dino": "DINOv2 ViT-L/14", "r34": "ResNet-34 ImageNet", "dfz": "DermFM-Zero", "dl": "DermLIP PanDerm-B", "panderm": "PanDerm-L (am. 17 reference)"}
P6_SEEN = {"dl", "dfz"}
P6_CELL_H = {("pad", "dino"): 0.6, ("pad", "r34"): 0.2, ("pad", "dfz"): 0.3, ("bcn", "dl"): 0.4, ("bcn", "dfz"): 0.1, ("bcn", "dino"): 2.4, ("bcn", "r34"): 0.6, ("bcn", "dfz_masked"): 1.0}                                                               # BCN20000 in the encoder's pretraining data (Derm1M)


def p6_sources(ds):
    """Label-free image sources per part: names, loader, masks.  PAD: registered E5 PNGs (+ am. 17 padx extension renders for training
    originals without a disc); BCN: registered LOC renderer on the fly."""
    from PIL import Image
    import p4
    cfg = p4.setup(ds)
    if ds == "pad":
        d = pd.read_csv("/workspace/data/final/loc/table_e5.csv"); st = [Path(n).stem + ".png" for n in d.img_id]; idm = dict(zip(st, d.img_id)); pres = dict(zip(st, d.pres.astype(bool)))
        L = Path("/workspace/data/final/loc"); PX = R.PRIV / "padx"; M = {k: cfg["M"][idm[k]] for k in st}
        ext = {v: set(f.name for f in (PX / v).glob("*.png")) for v in POS}
        def ld(part):
            if part == "clean": return lambda k: np.asarray(Image.open(L / "clean" / k).convert("RGB"))
            return lambda k, v=part: np.asarray(Image.open((L / v / k) if pres[k] else (PX / v / k)).convert("RGB"))
        names = {"clean": st, **{v: [k for k in st if pres[k] or k in ext[v]] for v in POS}}
        reg = lambda k, v: p4.render_disc(cfg["src"](idm[k]), cfg["place"](idm[k], v)); pres_ = pres
        return dict(names=names, loader=ld, M=M, registered=reg, present=pres_)
    sys.path[:0] = [str(R.ROOT / "scripts/replication/v7l_p1")]; import common as C
    nm = cfg["names"]; ld = lambda part: (cfg["src"] if part == "clean" else (lambda k, v=part: cfg["registered"](k, cfg["place"](k, v))))
    return dict(names={"clean": nm, **{v: nm for v in POS}}, loader=ld, M=cfg["M"], registered=lambda k, v: cfg["registered"](k, cfg["place"](k, v)), present={k: True for k in nm})


def p6_cached(ds, enc, part, view):
    """(names, array) of a reusable cache (Addendum B list), else None."""
    V = Path("/workspace/data/v8/feats")
    if ds != "bcn": return None
    if enc == "dfz" and view == "whole":
        z = np.load(f"/workspace/data/final/a3/dfz_bcn{'' if part == 'clean' else 'loc_' + part}.npz"); return [str(k) for k in z["keys"]], z["F"][:, :, 6].astype(np.float32).mean(1)
    if enc in ("dl", "dino") and part == "clean":
        sys.path[:0] = [str(R.ROOT / "scripts/replication/v7l_p1")]; import common as C
        return list(C.load_df().image), np.load(V / f"bcn_{enc}_{view}.npy").astype(np.float32)
    if enc == "dl" and part in POS:
        return list(pd.read_csv(V / f"bcnloc_{part}_new_names.csv").name.astype(str)), np.load(V / f"bcnloc_{part}_new_dl_{view}.npy").astype(np.float32)
    return None


def p6_encoder(enc):
    """(feats(x) -> (b, d) 8-view mean, tf).  dino / dl: v8feats pools with armv3.D4; dfz: v17 / a3feat model, G, F17.views; r34: torchvision
    ResNet-34 with the local smp-hub ImageNet weights, layer-4 global average pool, DINOv2's ImageNet transform."""
    import torch
    sys.path[:0] = [str(R.ROOT / "scripts/replication/v8"), str(R.ROOT / "scripts/replication/arm_v3"), str(R.ROOT / "scripts/replication/v17")]
    import v8feats as VF, armv3
    if enc in ("dino", "dl"):
        pool, tf = VF.encoder(enc); return (lambda x: sum(pool(T(x)) for T in armv3.D4) / 8), tf
    if enc == "dfz":
        import v17feat as F17
        cwd = os.getcwd(); os.chdir("/workspace/third_party/DermFM-Zero"); sys.path[:0] = ["/workspace/third_party/DermFM-Zero/src", "/workspace/third_party/DermFM-Zero/linear_probe"]
        m, tf = F17.R.model(); os.chdir(cwd)
        def feats(x):
            v = F17.views(x); bs = v.shape[0]; g, _ = m.visual(v.flatten(0, 1)); return g.float().view(bs, 8, -1).mean(1)
        return feats, tf
    if enc == "r34":
        import torchvision, torchvision.transforms as T
        from safetensors.torch import load_file
        m = torchvision.models.resnet34(); m.load_state_dict(load_file(str(next(Path("/workspace/.hf_home/hub/models--smp-hub--resnet34.imagenet/snapshots").glob("*/model.safetensors"))))); m.fc = torch.nn.Identity(); m = m.cuda().eval()
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        return (lambda x: sum(m(T_(x)) for T_ in armv3.D4) / 8), tf
    raise KeyError(enc)


def p6_run(feats, tf, names, load, M, views, bs=32):
    import torch, v8feats as VF
    class D(torch.utils.data.Dataset):
        def __len__(self): return len(names)
        def __getitem__(self, i): a = load(names[i]); m = M[names[i]]; return torch.stack([tf(VF.VIEWS[v](a, m)) for v in views])
    out = {v: [] for v in views}
    with torch.inference_mode():
        for x in torch.utils.data.DataLoader(D(), batch_size=bs, num_workers=4, pin_memory=True):
            x = x.cuda(non_blocking=True)
            for j, v in enumerate(views): f = feats(x[:, j]).float(); assert torch.isfinite(f).all(); out[v].append(f.cpu().numpy())
    return {v: np.concatenate(o) for v, o in out.items()}


def p6_store(ds, enc, part, view): return P6 / f"{enc}_{ds}_{part}_{view}.npy", P6 / f"{enc}_{ds}_{part}_names.csv"


def p6_extract():
    """GPU lane, label-free.  Cells in the frozen order; caches reused after the 16-image check; the rest extracted."""
    gate("x1_p6_extract", EST["p6_extract"])
    with R.Lock():
        sys.path[:0] = [str(R.ROOT / "scripts/replication/final"), str(R.ROOT / "scripts/replication/v8"), str(R.ROOT / "scripts/replication/v7l_p1")]
        import torch
        R.gpu_lane_start(); P6.mkdir(parents=True, exist_ok=True); log = []; srcs = {}
        for ds, enc in P6_CELLS:
            if (P6 / f"{enc}_{ds}.done").exists() or (P6 / f"{enc}_{ds}.stopped").exists(): continue
            ok, info = R.budget_ok(P6_CELL_H[(ds, enc)], other_hours=_other_hours("gpu"))
            if not ok: status(f"P6 cell {enc}/{ds}: not run (budget gate {info})"); break
            S = srcs.setdefault(ds, p6_sources(ds)); feats, tf = p6_encoder(enc); t0 = time.time(); stop = None
            for k in S["names"]["clean"][:20]:
                if not S["present"].get(k, True): continue
                for v in POS:
                    if ds == "pad" and not S["present"][k]: continue
                    assert (S["loader"](v)(k) == S["registered"](k, v)).all(), ("P6 render != registered", ds, k, v)
            cviews = ("whole",) if (ds, enc) == ("bcn", "dfz") else P6_VIEWS             # DermFM-Zero BCN masked view: last, if the gate allows
            for part in ("clean",) + POS:
                names = S["names"][part]; got = {}
                for view in cviews:
                    c = p6_cached(ds, enc, part, view)
                    if c is None: continue
                    pos_ = {n: i for i, n in enumerate(c[0])}; have = [n for n in names if n in pos_]
                    chk = [have[i] for i in np.random.default_rng(20261215).permutation(len(have))[:16]]
                    new = p6_run(feats, tf, chk, S["loader"](part), S["M"], [view])[view]; old = c[1][[pos_[n] for n in chk]]
                    err = float(np.max(np.abs(new - old) / np.maximum(1.0, np.abs(old))))
                    log.append({"dataset": ds, "encoder": enc, "part": part, "view": view, "cache_rows_used": len(have), "check_images": len(chk), "max_rel_err": err})
                    if err > P6_TOL: stop = f"cache check failed ({part}/{view}: {err:.2e} > {P6_TOL})"; break
                    got[view] = (have, c[1][[pos_[n] for n in have]])
                if stop: break
                for view in cviews:
                    have, arr = got.get(view, ([], np.zeros((0, 1), np.float32))); hs = set(have); todo = [n for n in names if n not in hs]
                    if todo:
                        new = p6_run(feats, tf, todo, S["loader"](part), S["M"], [view])[view]
                        arr = np.concatenate([arr.reshape(len(have), -1), new]) if len(have) else new; have = list(have) + todo
                    o = {n: i for i, n in enumerate(have)}; A_ = arr[[o[n] for n in names]].astype(np.float16)
                    f, fn = p6_store(ds, enc, part, view); np.save(f, A_); pd.DataFrame({"name": names}).to_csv(fn, index=False)
                    log.append({"dataset": ds, "encoder": enc, "part": part, "view": view, "images": len(names), "extracted": len(todo), "reused": len(names) - len(todo)})
                    print("X6_DONE", ds, enc, part, view, len(names), "extracted", len(todo), flush=True)
            if stop: (P6 / f"{enc}_{ds}.stopped").write_text(stop); status(f"P6 cell {enc}/{ds} STOPPED: {stop}")
            else: (P6 / f"{enc}_{ds}.done").write_text(f"{time.strftime('%F %H:%M UTC', time.gmtime())} {time.time() - t0:.0f}s")
            del feats; torch.cuda.empty_cache(); RESX1.mkdir(parents=True, exist_ok=True); pd.DataFrame(log).to_csv(RESX1 / "p6_extraction_log.csv", index=False)
        if (P6 / "dfz_bcn.done").exists() and not (P6 / "dfz_bcn_masked.done").exists() and all((P6 / f"{e}_{d}.done").exists() or (P6 / f"{e}_{d}.stopped").exists() for d, e in P6_CELLS):
            ok, info = R.budget_ok(P6_CELL_H[("bcn", "dfz_masked")], other_hours=_other_hours("gpu"))
            if ok:
                S = srcs.setdefault("bcn", p6_sources("bcn")); feats, tf = p6_encoder("dfz")
                for part in ("clean",) + POS:
                    names = S["names"][part]; A_ = p6_run(feats, tf, names, S["loader"](part), S["M"], ["masked"])["masked"].astype(np.float16)
                    f, fn = p6_store("bcn", "dfz", part, "masked"); np.save(f, A_); log.append({"dataset": "bcn", "encoder": "dfz", "part": part, "view": "masked", "images": len(names), "extracted": len(names), "reused": 0})
                (P6 / "dfz_bcn_masked.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime())); pd.DataFrame(log).to_csv(RESX1 / "p6_extraction_log.csv", index=False)
            else: status(f"P6 DermFM-Zero BCN masked view: not run (budget gate {info}); its masking arms are reported as not run")
        manifest_add({"stage": "x1 p6_extract", "files": R.file_hashes(sorted(P6.glob("*.npy")))})
        (PRIVX / "p6_extract.done").write_text(time.strftime("%F %H:%M UTC", time.gmtime()))
        status(f"P6 extraction (GPU lane, label-free): cells done {sorted(f.stem for f in P6.glob('*.done'))}, stopped {sorted(f.stem for f in P6.glob('*.stopped'))} (p6_extraction_log.csv).")



class P6Feats:
    def __init__(self, ds, enc):
        self.d = {}
        for part in ("clean",) + POS:
            for view in P6_VIEWS:
                f, fn = p6_store(ds, enc, part, view)
                if f.exists(): nm = list(pd.read_csv(fn).name.astype(str)); self.d[(part, view)] = ({n: i for i, n in enumerate(nm)}, np.load(f, mmap_mode="r"))
    def has(self, view): return all((p, view) in self.d for p in ("clean",) + POS)
    def get(self, part, view, keys):
        ix, A = self.d[(part, view)]; return np.asarray(A[[ix[str(k)] for k in keys]], np.float64)


def p6_raw(ds, F, view):
    """am. 17 A8 raw splits with the W blocks replaced by the encoder's single block (same rows, presence vectors, groups, flags)."""
    import stages as St
    raw = St.a8_raw_splits(ds); out = []
    for S in raw:
        key = (lambda r, S=S: [Path(str(n)).stem + ".png" for n in S["ids"][r]]) if ds == "pad" else (lambda r, S=S: [str(n) for n in S["ids"][r]])
        S2 = dict(S); S2["clean"] = lambda r, key=key: [F.get("clean", view, key(np.asarray(r, int)))]
        S2["disc"] = lambda r, v, key=key: [F.get(v, view, key(np.asarray(r, int)))]
        out.append(S2)
    return out


def p6_sets(raw):
    """stages.a8_sets for any number of blocks (its T0 loop assumes the four PanDerm blocks; P6 encoders give one).  Body otherwise identical."""
    import stages as St
    out = []
    for S in raw:
        tr, va, te, y = S["tr"], S["va"], S["te"], S["y"]; c = S["clean"](tr); di, do = S["disc"](tr, "inside"), S["disc"](tr, "outside"); n = len(tr)
        trip = ([np.concatenate([a, b, e]) for a, b, e in zip(c, di, do)], np.tile(y[tr], 3), np.tile(np.arange(n), 3), np.repeat([0, 1, 2], n),
                np.c_[np.repeat([0, 1, 1], n), np.tile(S["nat"][tr], (3, 1))] if S["nat"].shape[1] else np.repeat([0, 1, 1], n)[:, None])
        side = np.array([X.t0_position(i) for i in S["ids"][tr]]); t0 = [a.copy() for a in c]; ptr = np.asarray(S["pres_tr"], bool)
        for j in range(len(c)):
            m_in, m_out = ptr & (side == "inside"), ptr & (side == "outside"); t0[j][m_in] = di[j][m_in]; t0[j][m_out] = do[j][m_out]
        env = lambda rows, pres, v, S=S: X.env_blocks(S["clean"], S["disc"], rows, pres, v)
        pte = np.asarray(S["pres_te"], bool)
        out.append(dict(split=S["split"], trip=trip, t0=(t0, y[tr]), val={v: (env(va, np.asarray(S["pres_va"], bool), v), y[va]) for v in POS},
                        test={**{v: (env(te, pte, v), y[te], S["groups"][te], S["ids"][te], pte) for v in POS},
                              "clean": (S["clean"](te), y[te], S["groups"][te], S["ids"][te], np.zeros(len(te), bool))},
                        n_orig=n, train_class=np.bincount(y[tr], minlength=2).tolist(), train_pres=int(ptr.sum())))
    return out


def fit8p(arm, S, C, lam, flags=None):
    """stages.fit8 for any number of blocks (P6: one block); identical objective, flags, LEACE (core.leace_dxd) and validation."""
    from sklearn.metrics import roc_auc_score
    import stages as St, vf as VFm
    erase, pen = St.ARMS8[arm]
    if arm == "T0":
        Bt, yt = S["t0"]; h = X.PairHead(C).fit(Bt, yt, np.arange(len(yt)), -np.ones(len(yt), int)); h.used = []; return h, (lambda B: B), {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(S["val"][v][0])[:, 1])) for v in POS}
    Bt, yt, orig, var, A = S["trip"]; used = VFm.eligible(A, yt) if erase else []; f = None; Vb = {v: S["val"][v][0] for v in POS}
    if used:
        cut = np.cumsum([0] + [b.shape[1] for b in Bt]); fm = X.leace_dxd(np.concatenate(Bt, 1), yt, A[:, used]); nb = len(Bt)
        f = lambda B: (lambda Z: [Z[:, cut[i]:cut[i + 1]] for i in range(nb)])(fm(np.concatenate(B, 1))); Bt = f(Bt); Vb = {v: f(S["val"][v][0]) for v in POS}
    h = X.PairHead(C, lam if pen else 0.0).fit(Bt, yt, orig, var); h.used = used
    return h, (f or (lambda B: B)), {v: float(roc_auc_score(S["val"][v][1], h.predict_proba(Vb[v])[:, 1])) for v in POS}


class A7one(X.A7):
    def _sel(self, B): return [B[0]]


def m_sets(Sr, F, v):
    """Position-specific masked-view sets (registered location task): training / validation with the training presence, test reversed + clean."""
    env = lambda rows, pres: X.env_blocks(Sr["clean"], Sr["disc"], rows, np.asarray(pres, bool), v)
    tr, va, te = Sr["tr"], Sr["va"], Sr["te"]; A = np.c_[np.asarray(Sr["pres_tr"]).astype(int), Sr["nat"][tr]] if Sr["nat"].shape[1] else np.asarray(Sr["pres_tr"]).astype(int)[:, None]
    return dict(tr=(env(tr, Sr["pres_tr"]), Sr["y"][tr], A), va=(env(va, Sr["pres_va"]), Sr["y"][va]), te=(env(te, Sr["pres_te"]), Sr["y"][te]), cl=(Sr["clean"](te), Sr["y"][te]))


def m_select(M, erase):
    from sklearn.metrics import roc_auc_score
    import vf as VFm
    from probe import BlockProbe
    sc = {}
    for a in (0.5, 1.0):
        for c in CS6:
            h = A7one(a, c, erase, VFm.eligible, VFm.leace_map, BlockProbe).fit(M["tr"][0], M["tr"][1], M["tr"][2]); sc[(a, c)] = float(roc_auc_score(M["va"][1], h.predict_proba(M["va"][0])[:, 1]))
    best = max(sc.values()); k = sorted([q for q, x in sc.items() if x == best], key=lambda q: (q[1], q[0]))[0]
    return {"alpha": k[0], "C": k[1], "val_auroc": best}


CS6 = (0.3, 1.0, 3.0, 10.0, 30.0); P6_SHARED = ("C0", "T0", "C2", "T1", "T2", "T3", "T4"); P6_FAMILY = [("T1", "T0"), ("T1", "C2"), ("T3", "T1"), ("T4", "T2")]
P6_DESC = [("M2", "M1"), ("T4", "M2"), ("C2", "T0"), ("C0", "T0")]


def p6_cells():
    return [(ds, enc) for ds, enc in P6_CELLS if (P6 / f"{enc}_{ds}.done").exists()]


def p6_score():
    gate("x1_p6_score", EST["p6_score"])
    if not (PRIVX / "p6_extract.done").exists(): sys.exit("refused: P6 features missing")
    with R.Lock():
        import data as Dt, stages as St
        Dt.cpu_leace(); import vf as VFm
        from probe import BlockProbe
        chf = RESX1 / "choices_p6.json"; ck = R.Checkpoints("x1_p6", root=PRIVX / "checkpoints"); cells = p6_cells(); prepared = {}
        for ds, enc in cells:
            F = P6Feats(ds, enc); raw = {view: p6_raw(ds, F, view) for view in P6_VIEWS if F.has(view)}
            prepared[(ds, enc)] = (F, raw, p6_sets(raw["whole"]))
        if not chf.exists():                                                         # phase 1: validation only, frozen and pushed before any P6 test prediction
            choices = []
            for (ds, enc), (F, raw, sets) in prepared.items():
                for Sr, S in zip(raw["whole"], sets):
                    ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str)
                    for arm in P6_SHARED:
                        fit = (lambda _a, S_, C_, l_, arm=arm, ids_tr=ids_tr: fit_c(arm, S_, C_, ids_tr)) if arm in ("C0", "C2") else fit8p
                        c, _ = St.select8(S, "T1" if arm in ("C0", "C2") else arm, fit=fit); choices.append({"dataset": ds, "encoder": enc, "split": S["split"], "arm": arm, **c})
                        print("p6 dev", ds, enc, S["split"], arm, c.get("C"), c.get("lambda"), c.get("val_mean_auroc"), flush=True)
                    if "masked" in raw:
                        Srm = raw["masked"][[x["split"] for x in raw["whole"]].index(Sr["split"])]
                        for v in POS:
                            M = m_sets(Srm, F, v)
                            for arm, er in (("M1", False), ("M2", True)): c = m_select(M, er); choices.append({"dataset": ds, "encoder": enc, "split": S["split"], "arm": arm, "position": v, **c, "status": "ok"})
            json.dump({"study": "x1_p6", "amendment_sha1": R._sha(R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"), "cells": cells, "choices": choices}, open(chf, "w"), indent=1)
            status(f"FREEZE x1_p6: choices_p6.json (validation only; cells {cells}) committed before any P6 test prediction (sha1 {R._sha(chf)}).")
            assert push("A73 X1-P6: freeze cross-encoder choices (validation only, before any test prediction)", [chf, STATUS1]) == 0, "push of the frozen P6 choices failed"
        CH = json.load(open(chf)); C = {(c["dataset"], c["encoder"], c["split"], c["arm"], c.get("position")): c for c in CH["choices"]}
        mk = R.Marker(R.marker_key("x1_p6", "all", "all", "all", {"choices": R._sha(chf)}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_p6"}) == "resume": print("resuming an interrupted X1-P6 score", flush=True)
        rows = []; allP = {}
        for (ds, enc), (F, raw, sets) in prepared.items():
            if (ds, enc) not in {tuple(x) for x in CH["cells"]}: continue
            P, IV, folds = {}, {v: [] for v in POS}, []
            for j, (Sr, S) in enumerate(zip(raw["whole"], sets)):
                ids_tr = np.asarray(Sr["ids"])[Sr["tr"]].astype(str)
                def fn(S=S, ids_tr=ids_tr, Sr=Sr, j=j):
                    out = {}
                    for arm in P6_SHARED:
                        c = C[(ds, enc, S["split"], arm, None)]
                        if c.get("status") != "ok": continue
                        h, tf, vv = (fit_c(arm, S, c["C"], ids_tr) if arm in ("C0", "C2") else fit8p(arm, S, c["C"], c["lambda"]))
                        if X.material_failure(h): continue
                        assert abs((vv["inside"] + vv["outside"]) / 2 - c["val_mean_auroc"]) < 1e-12, ("P6 scoring fit != development fit", ds, enc, arm)
                        for v in POS: out[f"{arm}|{v}|reversed"] = h.predict_proba(tf(S["test"][v][0]))[:, 1]
                        out[f"{arm}|clean"] = h.predict_proba(tf(S["test"]["clean"][0]))[:, 1]
                    if "masked" in raw:
                        for v in POS:
                            M = m_sets(raw["masked"][j], F, v)
                            for arm, er in (("M1", False), ("M2", True)):
                                c = C[(ds, enc, S["split"], arm, v)]; h = A7one(c["alpha"], c["C"], er, VFm.eligible, VFm.leace_map, BlockProbe).fit(M["tr"][0], M["tr"][1], M["tr"][2])
                                out[f"{arm}|{v}|reversed"] = h.predict_proba(M["te"][0])[:, 1]; out[f"{arm}|{v}|clean"] = h.predict_proba(M["cl"][0])[:, 1]
                    return out, {}
                meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(S["trip"], {k: S["test"][k][0] for k in S["test"]}), "split": X.hash_arrays([S["test"][k][1:] for k in ("inside", "outside", "clean")]),
                        "config": X.hash_arrays(json.loads(json.dumps([C[k] for k in sorted(C, key=repr) if k[0] == ds and k[1] == enc and k[2] == S["split"]], default=str)))}
                arr, _ = ck.run((ds, enc, S["split"], "all"), meta, fn)
                for k, a in arr.items():
                    parts = k.split("|")
                    if len(parts) == 2: [P.setdefault((parts[0], v, "clean"), []).append(a) for v in POS]
                    else: P.setdefault((parts[0], parts[1], parts[2]), []).append(a)
                for v in POS: IV[v].append(S["test"][v][4])
                folds.append((S["test"]["clean"][1], S["test"]["clean"][2]))
            P = {k: p for k, p in P.items() if len(p) == len(folds)}; save_P(f"p6_{ds}_{enc}", folds, P, IV); allP[(ds, enc)] = (folds, P, IV)
        rows = p6_rows(allP)
        pd.DataFrame(rows).to_csv(RESX1 / "p6_cross_encoder_full.csv", index=False); p6_summary(rows)
        mk.finish({"study": "x1_p6", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-P6 scored (x): cells {sorted(allP)}; {len(rows)} rows (p6_cross_encoder_full.csv, p6_cross_encoder.csv, p6_cross_encoder.png).")


def p6_reference(ds):
    """PanDerm-L: saved am. 17 A8 T0-T4, X1-P1B C0 / C2 (same test rows and order), saved A1 / A7 as M1 / M2 analogues."""
    import stages as St
    sv = _saved8(ds); Pb = load_P(f"p1b_{ds}")[1]; P = {}
    for S in St.a8_raw_splits(ds):
        sp = S["split"]
        for t in ("T0", "T1", "T2", "T3", "T4"):
            for v in POS: P.setdefault((t, v, "reversed"), []).append(sv[(sv.split == sp) & (sv.arm == t) & (sv.position == v)].p1.to_numpy())
            for v in POS: P.setdefault((t, v, "clean"), []).append(sv[(sv.split == sp) & (sv.arm == t) & (sv.position == "clean")].p1.to_numpy())
    for (a, v, t), arrs in Pb.items():
        if a in ("C0", "C2"): P[(a, v, t)] = arrs
    return P


def p6_rows(allP):
    rows = []; K = 4 * len(allP)
    for (ds, enc), (folds, P, IV) in allP.items():
        base = {"study": "x1_p6", "dataset": ds, "encoder": enc, "encoder_name": P6_NAME[enc], "pretraining_may_include_test_images": bool(ds == "bcn" and enc in P6_SEEN)}
        E = Ev(folds, P); rows += counts(base, folds) + metric_rows(base, E, folds, P, IV, ("reversed", "clean"))
        for a, b in P6_FAMILY:
            if all((x, v, "reversed") in P for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, "worst", "reversed", K, f"exploratory (k = {K}: 4 x cells)"))
        for a, b in P6_FAMILY + P6_DESC:
            if not all((x, v, "reversed") in P for x in (a, b) for v in POS): continue
            for pos in ("inside", "outside", "interaction"): rows.append(contrast_row(base, E, a, b, pos, "reversed"))
            rows.append(contrast_row(base, E, a, b, "inside", "clean", label=f"{a} - {b} (clean)"))
            if (a, b) in P6_DESC: rows.append(contrast_row(base, E, a, b, "worst", "reversed"))
            for m in ("bacc", "sensitivity", "specificity"): rows.append(contrast_row(base, E, a, b, "worst", "reversed", m=m))
        Pr = p6_reference(ds); Pj = {**{(f"{a}@{enc}", v, t): p for (a, v, t), p in P.items()}, **{(f"{a}@panderm", v, t): p for (a, v, t), p in Pr.items()}}; Ej = Ev(folds, Pj)
        for a, b in P6_FAMILY:                                                        # encoder x method interaction vs PanDerm-L, shared draws
            ks = [(f"{x}@{e}", v, "reversed") for x in (a, b) for e in (enc, "panderm") for v in POS]
            if not all(k in Pj for k in ks): continue
            de = _d(Ej, f"{a}@{enc}", "worst", "reversed")[0] - _d(Ej, f"{b}@{enc}", "worst", "reversed")[0]; dp = _d(Ej, f"{a}@panderm", "worst", "reversed")[0] - _d(Ej, f"{b}@panderm", "worst", "reversed")[0]
            pe = _d(Ej, f"{a}@{enc}", "worst", "reversed")[1] - _d(Ej, f"{b}@{enc}", "worst", "reversed")[1]; pp = _d(Ej, f"{a}@panderm", "worst", "reversed")[1] - _d(Ej, f"{b}@panderm", "worst", "reversed")[1]
            iv = X.interval(de - dp)
            rows.append({"mark": "x", **base, "family": "descriptive (encoder x method)", "contrast": f"({a} - {b})[{enc}] - ({a} - {b})[PanDerm-L]", "a": a, "b": b, "position": "worst", "test": "reversed",
                         "metric": "auroc", "value": pe - pp, "a_value": pe, "b_value": pp, "lo95": iv["lo95"], "hi95": iv["hi95"], "p": iv["p"], "n_usable": iv["n_usable"], "n_undefined": iv["n_undefined"]})
    for ds in sorted({d for d, _ in allP}):                                           # PanDerm-L reference rows (saved predictions, same draws)
        folds = next(v[0] for k, v in allP.items() if k[0] == ds); Pr = p6_reference(ds); E = Ev(folds, Pr); base = {"study": "x1_p6", "dataset": ds, "encoder": "panderm", "encoder_name": P6_NAME["panderm"], "pretraining_may_include_test_images": False}
        for a, b in P6_FAMILY:
            if all((x, v, "reversed") in Pr for x in (a, b) for v in POS): rows.append(contrast_row(base, E, a, b, "worst", "reversed", 1, "reference (saved am. 17 / X1-P1B)"))
        rows += metric_rows(base, E, folds, Pr, {}, ("reversed", "clean"))
    return rows


def p6_summary(rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = pd.DataFrame(rows); A = D[(D.get("kind") == "arm") & (D.position.isin(["inside", "outside", "worst"]))]
    T = A.pivot_table(index=["dataset", "encoder", "arm"], columns=["test", "position"], values="auroc").reset_index()
    T.columns = ["_".join([c for c in col if c]) if isinstance(col, tuple) else col for col in T.columns]
    W = A[(A.position == "worst") & (A.test == "reversed")][["dataset", "encoder", "arm", "bacc", "sensitivity", "specificity"]]
    T = T.merge(W, on=["dataset", "encoder", "arm"], how="left").rename(columns={"bacc": "worst_reversed_bacc", "sensitivity": "worst_reversed_sensitivity", "specificity": "worst_reversed_specificity"})
    Cn = D[D.family.astype(str).str.startswith(("exploratory", "reference")) & (D.position == "worst")]
    Cw = Cn.pivot_table(index=["dataset", "encoder"], columns="contrast", values="value").add_prefix("d_worst_reversed_auroc: ").reset_index()
    T = T.merge(Cw, on=["dataset", "encoder"], how="left"); T.insert(0, "mark", "x"); T.to_csv(RESX1 / "p6_cross_encoder.csv", index=False)
    cs = [f"{a} - {b}" for a, b in P6_FAMILY]; dss = sorted(Cn.dataset.unique()); fig, axs = plt.subplots(1, len(dss), figsize=(6 * len(dss), 4), squeeze=False)
    for ax, ds in zip(axs[0], dss):
        Q = Cn[Cn.dataset == ds]; encs = list(dict.fromkeys(["panderm"] + [e for e in Q.encoder if e != "panderm"])); w = 0.8 / max(len(encs), 1)
        for i, e in enumerate(encs):
            q = Q[Q.encoder == e].set_index("contrast").reindex(cs); x = np.arange(len(cs)) + i * w
            ax.errorbar(x, q.value, yerr=[q.value - q.lo95, q.hi95 - q.value], fmt="o", capsize=3, label=P6_NAME[e] + (" *" if ds == "bcn" and e in P6_SEEN else ""))
        ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(np.arange(len(cs)) + 0.4 - w / 2); ax.set_xticklabels(cs); ax.set_title(f"{ds.upper()}: worst-position reversed AUROC difference (95 % CI)")
        ax.legend(fontsize=7)
    fig.text(0.01, 0.01, "Exploratory. * encoder pretraining may include BCN20000 images.", fontsize=7); fig.tight_layout(); fig.savefig(RESX1 / "p6_cross_encoder.png", dpi=150); plt.close(fig)



# ------------------------------------------------------------------ X1-P5 B4 (author brief B4_AGENT.md, authorised 2026-12-19 ~09:40; CPU only)
B4DIR = HERE / "B4"; B4_ARMS = ("ce", "b4", "uniform", "sqrt_weight"); B4_SEED = 20261215


def _b4_paths():
    for q in ("scripts/replication/v7l_p1", "scripts/replication/v8", "scripts/replication/final"):
        if str(R.ROOT / q) not in sys.path: sys.path.insert(0, str(R.ROOT / q))


def _b4_head():
    _b4_paths(); sys.path.insert(0, str(B4DIR)); import b4_head as BH; return BH


def b4_pad_data():
    import data as Dt
    import padgroup as PG, vfpd
    d, y, g, fo, spl, sha = PG.folds(); CLS = list(PG.pad_classes(d)); dup = PG.dup32(d)
    S = pd.read_csv(R.ROOT / "results/final/padgroup_vfimgpd_scores.csv.gz")
    ch = json.load(open(R.ROOT / "results/final/padgroup_vfimgpd.json"))["choices"]; c2 = json.load(open(R.RESX / "choices_b2.json"))
    tau_ref = {(r["fold"], r["method"]): r["tau"] for r in json.load(open(R.ROOT / "results/final/padgroup_la_star_tau.json"))}
    assert (S.image.to_numpy() == d.image.to_numpy()).all() and (S.label.to_numpy() == y).all()
    taus = {}
    for r in c2["choices"]:
        if r.get("method") == "vF-img-PD": taus[r["fold"]] = r["B1"]["tau"]
    assert all(taus[k] == tau_ref[(k, "vF-img-PD-LA")] for k in range(5)), "B1 tau != am. 15 record"
    return dict(d=d, y=y, g=g, fo=fo, spl=spl, sha=sha, classes=CLS, dup=dup, saved=S[[f"vF-img-PD|p{j}" for j in range(6)]].to_numpy(), choices=ch, tau=taus,
                blocks=lambda: vfpd.blocks("pad", "pad_e7", list(d.image)))


def b4_ham_split():
    """Their HAM_clean split if lesion-disjoint, else the first prespecified lesion-disjoint E6 re-split (rs0: StratifiedGroupKFold(10, shuffle, 0), test fold 0, val fold 1)."""
    sys.path[:0] = [str(R.ROOT / "scripts/replication/v7l_p1")]; import e6
    from sklearn.model_selection import StratifiedGroupKFold
    df = pd.read_csv(e6.CSV); Y = df.label.to_numpy(); les = df.lesion_id.to_numpy(); rep = {}
    their = {s: np.flatnonzero((df.split == s).to_numpy()) for s in ("train", "val", "test")}
    def overl(i): L = {s: set(les[v]) for s, v in i.items()}; return {"train&val": len(L["train"] & L["val"]), "train&test": len(L["train"] & L["test"]), "val&test": len(L["val"] & L["test"])}
    rep["their"] = {"n": {s: len(v) for s, v in their.items()}, "lesion_overlaps": overl(their), "rows_outside_splits": int((~df.split.isin(["train", "val", "test"])).sum())}
    if sum(rep["their"]["lesion_overlaps"].values()) == 0: return df, their, "their (HAM_clean)", rep
    fo = np.empty(len(df), int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, les)): fo[te] = f
    rs0 = {"test": np.flatnonzero(fo == 0), "val": np.flatnonzero(fo == 1), "train": np.flatnonzero((fo != 0) & (fo != 1))}
    rep["rs0"] = {"n": {s: len(v) for s, v in rs0.items()}, "lesion_overlaps": overl(rs0)}
    if sum(rep["rs0"]["lesion_overlaps"].values()) != 0: return df, None, None, rep
    return df, rs0, "E6 rs0 (first lesion-disjoint re-split)", rep


def b4_preflight():
    """CPU, no fit on real data: identities, counts, maps, parity of saved B0 / B1 decisions, HAM split choice, timing on synthetic fixtures."""
    gate("x1_b4_preflight", 0.3)
    with R.Lock(path=PRIVX / "run_b4_preflight.lock"):                                # own lock: read-only checks, run beside P6 scoring (author's go-ahead 19 Dec)
        _b4_paths()
        import subprocess, d7
        BH = _b4_head(); out = {"code": {f.name: R._sha(f) for f in (B4DIR / "b4_head.py", B4DIR / "test_b4.py")}}
        t = subprocess.run([sys.executable, "-m", "unittest", "-v"], cwd=B4DIR, capture_output=True, text=True); out["unittest"] = t.stderr.strip().splitlines()[-1]; assert t.returncode == 0, t.stderr
        P = b4_pad_data(); y, K = P["y"], 6; dec0 = P["saved"].argmax(1); dec1 = np.zeros(len(y), int)
        for k, (tr, va, te) in enumerate(P["spl"]):
            prior = np.bincount(y[tr], minlength=K) / len(tr); dec1[te] = d7.la_decide(P["saved"][te], prior, P["tau"][k])
            for nm_, rows in (("train", tr), ("val", va), ("test", te)): assert set(np.unique(y[rows])) == set(range(K)), ("class missing", k, nm_)
        a0, b0 = d7.acc_bacc(y, dec0, K); a1, b1 = d7.acc_bacc(y, dec1, K)
        out["pad"] = {"images": len(y), "patients": len(set(P["g"])), "fold_hash": P["sha"][:12], "classes": P["classes"], "counts": np.bincount(y, minlength=K).tolist(),
                      "B0_bacc": b0, "B1_bacc": b1, "B1_acc": a1, "B0_acc": a0, "taus": P["tau"], "choices": [{"alpha": c["alpha"], "C": c["C"]} for c in P["choices"]], "dup32": int(P["dup"].sum())}
        assert abs(b0 - 0.636164) < 5e-7 and abs(b1 - 0.680648) < 5e-7 and abs(a1 - 0.751523) < 5e-7, ("B0 / B1 parity", b0, b1, a1)
        df, sp, which, rep = b4_ham_split(); out["ham"] = {"split_audit": rep, "split_used": which}
        if sp is not None:
            yh = df.label.to_numpy(); out["ham"].update({"classes_train_val_test_all_present": all(set(np.unique(yh[v])) == set(range(7)) for v in sp.values()),
                                                       "duplicate_image_ids": int(df.image.duplicated().sum()), "counts_train": np.bincount(yh[sp["train"]], minlength=7).tolist(),
                                                       "test_images": len(sp["test"]), "test_lesions": int(len(set(df.lesion_id.to_numpy()[sp["test"]])))})
            out["ham"]["alpha_C_source"] = "frozen (0.5, 10) for HAM_clean (results/final/complete_rows/panderm_ham.csv)" if which.startswith("their") else "none frozen for rs0: vF-img-PD grid on rs0 train / val by weighted F1, once, for CE"
        rng = np.random.default_rng(0); tm = {}
        for nm_, n, D, K_ in (("pad", 1400, 8192, 6), ("ham", 8000, 8192, 7)):
            Xs = rng.normal(size=(n, D)) / np.sqrt(D); ys = np.arange(n) % K_; t0 = time.time(); BH.fit(Xs, ys, K_, 10.0, "b4"); tm[nm_] = time.time() - t0
        out["timing_synthetic_s_per_fit"] = tm
        est = (5 * 4 * tm["pad"] + 4 * tm["ham"] + (60 * 30 if which and not which.startswith("their") else 0)) / 3600 + 0.3; out["estimate_hours"] = est
        RESX1.mkdir(parents=True, exist_ok=True); json.dump(out, open(RESX1 / "b4_preflight.json", "w"), indent=1, default=str)
        status(f"B4 preflight (no real-data fit): PAD parity B0 {b0:.6f} / B1 {b1:.6f} (acc {a1:.6f}); HAM split: {which}; unittest {out['unittest']}; estimate {est:.2f} h (b4_preflight.json).")



def b4_draws(groups, strata, draws=10000, seed=B4_SEED):
    """The b4_head.paired_bacc resampling schedule (same rng calls), as per-draw group multiplicities, for any metric."""
    groups = np.asarray(groups); strata = np.asarray(strata); _, first, idx = np.unique(groups, return_index=True, return_inverse=True)
    pools = [np.flatnonzero(strata[first] == f) for f in np.unique(strata)]; n = idx.max() + 1; rng = np.random.default_rng(seed); W = np.zeros((draws, n), np.int32)
    for i in range(draws):
        sample = np.concatenate([pool[rng.integers(len(pool), size=len(pool))] for pool in pools]); W[i] = np.bincount(sample, minlength=n)
    return idx, W


def b4_boot(y, a, b, idx, W, K):
    """Paired per-draw differences (a - b) in BACC (macro recall, missing-class draws undefined) and accuracy."""
    n = idx.max() + 1; ct = np.zeros((n, K)); dr = np.zeros((n, K)); ca = np.zeros(n); da = np.zeros(n)
    np.add.at(ct, (idx, y), 1); np.add.at(dr, (idx, y), (a == y).astype(float) - (b == y).astype(float)); np.add.at(ca, idx, 1); np.add.at(da, idx, (a == y).astype(float) - (b == y).astype(float))
    den = W @ ct; ok = den.min(1) > 0; bacc = np.full(len(W), np.nan); bacc[ok] = np.mean((W[ok] @ dr) / den[ok], 1); acc = (W @ da) / (W @ ca)
    return bacc, acc


def b4_ci(pt, d, k=2):
    d = d[np.isfinite(d)]; q = (0.0125, 0.9875) if k == 2 else (0.025, 0.975)
    return {"value_pp": 100 * pt, "lo95_pp": 100 * float(np.quantile(d, 0.025)), "hi95_pp": 100 * float(np.quantile(d, 0.975)), "lo_adj_pp": 100 * float(np.quantile(d, q[0])),
            "hi_adj_pp": 100 * float(np.quantile(d, q[1])), "p": X.p_two_sided(d), "n_usable": int(len(d)), "n_undefined": int(10000 - len(d))}


def b4_fit_fold(BH, m, Btr, ytr, Bva, Bte, K, C):
    """Exact final feature matrices of the fitted VF object (training-only transforms), and the four heads."""
    f = lambda B: m.m.features(m._t(B)); Xtr, Xva, Xte = f(Btr), f(Bva), f(Bte); out = {"_ref_val": m.predict_proba(Bva), "_ref_test": m.predict_proba(Bte)}; info = {}
    for arm in B4_ARMS:
        h = BH.fit(Xtr, ytr, K, C, arm); out[f"{arm}|val_logits"] = h.logits(Xva); out[f"{arm}|test_logits"] = h.logits(Xte); info[arm] = {"iterations": h.iterations}
        if arm == "ce": info["ce_prior"] = h.prior.tolist()
    return out, info


def b4_score():
    gate("x1_b4_score", 2.0)
    reg = R.ROOT / "docs/extensions/x1_followup/AMENDMENT_X1.md"
    if "Addendum C" not in reg.read_text(): sys.exit("refused: B4 registration (Addendum C) not frozen")
    with R.Lock():
        _b4_paths()
        import d7, vf as VFm
        from scipy.special import softmax
        BH = _b4_head(); ck = R.Checkpoints("x1_b4", root=PRIVX / "checkpoints"); rows, res = [], {}
        mk = R.Marker(R.marker_key("x1_b4", "pad+ham", "all", "all", {"registration": R._sha(reg), "code": R._sha(B4DIR / "b4_head.py")}), root=PRIVX / "markers")
        if mk.begin({"study": "x1_b4"}) == "resume": print("resuming an interrupted X1-B4 score", flush=True)
        # PAD: five patient folds, saved (alpha, C), saved B1 tau per fold
        P = b4_pad_data(); y, K = P["y"], 6; Bk = P["blocks"](); n = len(y); Z = {a: np.zeros((n, K)) for a in B4_ARMS}; dec = {}; prior_of = np.zeros((n, K)); tau_of = np.zeros(n); parity = []
        for k, (tr, va, te) in enumerate(P["spl"]):
            c = P["choices"][k]
            def fn(c=c, tr=tr, va=va, te=te):
                m = VFm.VF(c["alpha"], c["C"], True).fit([b[tr] for b in Bk], y[tr]); return b4_fit_fold(BH, m, [b[tr] for b in Bk], y[tr], [b[va] for b in Bk], [b[te] for b in Bk], K, c["C"])
            meta = {"protocol": R.proto_hash(), "features": X.hash_arrays([b[np.r_[tr, va, te]] for b in Bk]), "split": X.hash_arrays(tr, va, te, y[np.r_[tr, va, te]], P["g"][np.r_[tr, va, te]]),
                    "config": X.hash_arrays(json.loads(json.dumps({**c, "arms": list(B4_ARMS)}, sort_keys=True, default=str))), "fold_sha": P["sha"]}
            arr, info = ck.run(("pad6", f"fold{k}", "all", "b4"), meta, fn)
            dev = float(np.abs(arr["_ref_test"] - P["saved"][te]).max()); parity.append({"cohort": "pad", "fold": k, "refit_vs_saved_max_abs": dev,
                                                                                         "ce_vs_blockprobe_test_max_abs": float(np.abs(softmax(arr["ce|test_logits"], 1) - arr["_ref_test"]).max())})
            if dev >= 1e-8: status(f"B4 STOPPED: PAD fold {k} parity {dev:.2e} >= 1e-8"); sys.exit("B4 stopped: parity")
            for a in B4_ARMS: Z[a][te] = arr[f"{a}|test_logits"]
            prior_of[te] = np.bincount(y[tr], minlength=K) / len(tr); tau_of[te] = P["tau"][k]
        fo = P["fo"]; res["pad"] = dict(y=y, Z=Z, prior=prior_of, tau=tau_of, groups=P["g"], strata=fo, classes=P["classes"], dup=P["dup"], saved=P["saved"])
        # HAM: lesion-disjoint split (preflight), alpha / C frozen or grid once for CE, tau from CE validation (B1 rule)
        df, sp, which, _ = b4_ham_split()
        if sp is None: rows.append({"mark": "x", "cohort": "ham", "status": "stopped: no lesion-disjoint split"})
        else:
            import vfpd
            yh = df.label.to_numpy(); Bh = vfpd.blocks("ham", "ham", list(df.image)); tr, va, te = sp["train"], sp["val"], sp["test"]
            def fnh():
                if which.startswith("their"): a_, c_, sc = 0.5, 10.0, None
                else: a_, c_, sc = VFm.grid(lambda a, c: VFm.score("wf1", yh[va], VFm.VF(a, c, True).fit([b[tr] for b in Bh], yh[tr]).predict_proba([b[va] for b in Bh])))
                m = VFm.VF(a_, c_, True).fit([b[tr] for b in Bh], yh[tr]); o, inf = b4_fit_fold(BH, m, [b[tr] for b in Bh], yh[tr], [b[va] for b in Bh], [b[te] for b in Bh], 7, c_)
                inf.update({"alpha": a_, "C": c_, "grid": sc}); return o, inf
            meta = {"protocol": R.proto_hash(), "features": X.hash_arrays([b[np.r_[tr, va, te]] for b in Bh]), "split": X.hash_arrays(tr, va, te, yh[np.r_[tr, va, te]]), "config": X.hash_arrays([which, list(B4_ARMS)])}
            arr, info = ck.run(("ham7", which.split()[0], "all", "b4"), meta, fnh)
            prior = np.bincount(yh[tr], minlength=7) / len(tr); zv = arr["ce|val_logits"]; base = np.mean(zv.argmax(1) == yh[va]); cand = []
            for t_ in (0.0, 0.5, 1.0):                                                 # b4_head.b1_tau rule on the CE validation logits
                okk = np.argmax(zv - t_ * np.log(prior), 1) == yh[va]
                if okk.mean() >= base - 0.010 - 1e-12: cand.append((np.mean(np.bincount(yh[va], weights=okk, minlength=7) / np.bincount(yh[va], minlength=7)), -t_))
            tau_h = -max(cand)[1]; parity.append({"cohort": "ham", "split": which, "alpha": info.get("alpha"), "C": info.get("C"), "tau": tau_h,
                                                  "ce_vs_blockprobe_test_max_abs": float(np.abs(softmax(arr["ce|test_logits"], 1) - arr["_ref_test"]).max())})
            classes_h = [str(i) for i in range(7)]
            res["ham"] = dict(y=yh[te], Z={a: arr[f"{a}|test_logits"] for a in B4_ARMS}, prior=np.tile(prior, (len(te), 1)), tau=np.full(len(te), tau_h), groups=df.lesion_id.to_numpy()[te].astype(str),
                              strata=np.zeros(len(te), int), classes=classes_h, dup=None, saved=None)
        save = {}
        for coh, r in res.items():
            for a, z in r["Z"].items(): save[f"{coh}|{a}"] = z
            save[f"{coh}|y"] = r["y"]; save[f"{coh}|tau"] = r["tau"]; save[f"{coh}|prior"] = r["prior"]
        np.savez_compressed(PRIVX / "preds_b4.npz", **save); json.dump(parity, open(PRIVX / "b4_parity.json", "w"), indent=1)
        rows += b4_rows(res, parity); pd.DataFrame(rows).to_csv(RESX1 / "b4_results.csv", index=False); json.dump(parity, open(RESX1 / "b4_parity.json", "w"), indent=1)
        mk.finish({"study": "x1_b4", "rows": len(rows), "units_reused": len(ck.reused), "units_computed": len(ck.computed)})
        status(f"X1-B4 scored (x): {len(rows)} rows (b4_results.csv, b4_parity.json).")


def b4_rows(res, parity):
    from scipy.special import softmax, log_softmax
    rows = []; prim = {}
    for coh, r in res.items():
        y, Zs, K = r["y"], r["Z"], len(r["classes"]); lp = np.log(r["prior"]); idx, W = b4_draws(r["groups"], r["strata"])
        D = {}
        for a, z in Zs.items(): D[f"{a}|raw"] = z.argmax(1); D[f"{a}|tau"] = np.argmax(z - r["tau"][:, None] * lp, 1)
        base = {"mark": "x", "study": "x1_b4", "cohort": coh}
        for key, pr in D.items():
            rows.append({**base, "kind": "decision metrics", "arm": key, **X.mc_metrics(y, pr, r["classes"], g=r["groups"], ref=D["ce|raw"])})
            rows[-1]["worst_recall"] = float(np.nanmin([rows[-1][f"recall_{c}"] for c in r["classes"]]))
        for a, z in Zs.items(): rows.append({**base, "kind": "raw probability metrics (not the shifted decisions)", "arm": a, **X.prob_metrics(y, softmax(z, 1), r["classes"])})
        pairs = [("b4|tau", "ce|tau", "primary (k = 2: PAD, HAM)"), ("b4|raw", "ce|raw", "descriptive (raw B4 vs B0)"), ("uniform|tau", "ce|tau", "descriptive control"),
                 ("sqrt_weight|tau", "ce|tau", "descriptive control"), ("b4|tau", "uniform|tau", "descriptive control"), ("b4|tau", "ce|raw", "descriptive (vs B0)")]
        for a, b, fam in pairs:
            bb, aa = b4_boot(y, D[a], D[b], idx, W, K); ptb = X.mc_metrics(y, D[a], r["classes"])["bacc"] - X.mc_metrics(y, D[b], r["classes"])["bacc"]; pta = float((D[a] == y).mean() - (D[b] == y).mean())
            rows.append({**base, "kind": "paired contrast", "family": fam, "contrast": f"{a} - {b}", "metric": "bacc", **b4_ci(ptb, bb, 2 if fam.startswith("primary") else 1)})
            rows.append({**base, "kind": "paired contrast", "family": "descriptive", "contrast": f"{a} - {b}", "metric": "accuracy", **b4_ci(pta, aa, 1)})
            if fam.startswith("primary"):
                BH = _b4_head(); ref = BH.paired_bacc(y, D[a].astype(int), D[b].astype(int), r["groups"], K, strata=r["strata"])
                assert abs(ref[0] - ptb) < 1e-12 and np.allclose(ref[1], bb, equal_nan=True), "b4_boot != b4_head.paired_bacc"
                prim[coh] = rows[-2]
        if r.get("dup") is not None:                                                   # PAD without the 32 byte-identical images (no refit)
            m = ~r["dup"]
            for key in ("ce|raw", "ce|tau", "b4|tau", "b4|raw"): rows.append({**base, "kind": "decision metrics excluding 32 byte-identical images", "arm": key, **X.mc_metrics(y[m], D[key][m], r["classes"])})
    # consistent-benefit rule (brief §4), descriptive
    def g(coh, arm, met): return next(x[met] for x in rows if x.get("cohort") == coh and x.get("kind") == "decision metrics" and x.get("arm") == arm)
    if all(c in res for c in ("pad", "ham")):
        crit = {c: {"bacc_gain_vs_B1": g(c, "b4|tau", "bacc") - g(c, "ce|tau", "bacc"), "acc_loss_vs_B0_le_1pp": g(c, "b4|tau", "accuracy") >= g(c, "ce|raw", "accuracy") - 0.01,
                    "macro_f1_ge_B1": g(c, "b4|tau", "macro_f1") >= g(c, "ce|tau", "macro_f1"), "primary_ci_excludes_0": bool(prim[c]["lo_adj_pp"] > 0 or prim[c]["hi_adj_pp"] < 0)} for c in ("pad", "ham")}
        rows.append({"mark": "x", "study": "x1_b4", "kind": "consistent-benefit rule", "detail": json.dumps(crit),
                     "consistent_practical_benefit": all(v["bacc_gain_vs_B1"] > 0 and v["acc_loss_vs_B0_le_1pp"] and v["macro_f1_ge_B1"] for v in crit.values()),
                     "evidence": "inconclusive" if not all(v["primary_ci_excludes_0"] for v in crit.values()) else "intervals exclude 0"})
    rows.append({"mark": "x", "study": "x1_b4", "kind": "secondary robustness", "detail": "multiclass shortcut robustness untested (no paired multiclass clean / inside / outside cached views)"})
    return rows

def _cmp(new, old):
    """Row-by-row comparison of a regenerated table with the committed one: same shape and columns, non-numeric cells equal, numeric max |diff|."""
    new = new.reset_index(drop=True); old = old.reset_index(drop=True)
    if list(new.columns) != list(old.columns) or len(new) != len(old): return {"same_shape": False, "rows_new": len(new), "rows_old": len(old), "max_abs_diff": np.nan, "text_mismatches": np.nan}
    num = [c for c in old.columns if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c])]; txt = [c for c in old.columns if c not in num]
    a, b = new[num].to_numpy(float), old[num].to_numpy(float); both = np.isnan(a) & np.isnan(b); d = np.where(both, 0.0, np.abs(a - b)); d = np.where(np.isnan(d), np.inf, d)
    s = lambda x: x.astype(object).fillna("<NA>").astype(str)                       # empty cells compare equal (NaN != NaN otherwise)
    tm = int(sum((s(new[c]) != s(old[c])).sum() for c in txt))
    return {"same_shape": True, "rows_new": len(new), "rows_old": len(old), "max_abs_diff": float(d.max()) if d.size else 0.0, "text_mismatches": tm}


def regen(*only):
    """CPU, no fit: rebuild every X1 aggregate table from the saved private predictions (load_P) and compare with the committed table.
    Regenerated tables go to PRIVX/regen/; the comparison to results/extensions/x1_followup/regen_check.csv."""
    out = PRIVX / "regen"; out.mkdir(parents=True, exist_ok=True); chk = []
    def rd(name): return pd.read_csv(RESX1 / name)
    def done(study, table, rows):
        new = pd.DataFrame(rows); new.to_csv(out / table, index=False); new = pd.read_csv(out / table)
        r = {"study": study, "table": table, **_cmp(new, rd(table))}; chk.append(r); print("REGEN", r, flush=True)
    with R.Lock(path=PRIVX / "run_regen.lock"):
        import data as Dt, stages as St                                              # data sets the module paths (boot, vf, probe) as in the scoring stages
        if not only or "p1a" in only:
            rows = []
            for ds in ("pad", "bcn"): f, P, IV, _ = load_P(f"p1a_{ds}"); rows += p1a_rows(ds, f, P, IV)
            done("p1a", "p1a_attribution.csv", rows)
        if not only or "p1b" in only:
            rows = []
            for ds in ("pad", "bcn", "ham", "cbd"):
                if (PRIVX / f"preds_p1b_{ds}.json").exists(): f, P, IV, _ = load_P(f"p1b_{ds}"); rows += p1b_rows(ds, f, P, IV)
            done("p1b", "p1b_mechanism.csv", rows)
        if not only or "a10" in only:
            rows = []
            for ds in ("pad", "bcn"): f, P, IV, ex = load_P(f"a10_{ds}"); rows += a10_rows(ds, f, P, IV, ex["excluded_test_images"])
            done("a10", "a10_masks.csv", rows)
        if not only or "a9" in only:
            f, P, IV, ex = load_P("a9_bcn")
            with np.load(PRIVX / "preds_a9_bcn_donors.npz") as z: don = [z[f"f{j}"] for j in range(len(f))]
            done("a9", "a9_real_artifact.csv", a9_rows(f, P, IV, ex["excluded_test_images"], don))
        if not only or "a11" in only:
            rows = []
            for ds in ("pad", "bcn"): f, P, IV, ex = load_P(f"a11_{ds}"); rows += a11_rows(ds, f, P, IV, ex["excluded_test_images"])
            done("a11", "a11_overlap.csv", rows)
        if (not only or "p6" in only) and (RESX1 / "p6_cross_encoder_full.csv").exists():
            allP = {(ds, enc): load_P(f"p6_{ds}_{enc}")[:3] for ds, enc in p6_cells() if (PRIVX / f"preds_p6_{ds}_{enc}.json").exists()}
            done("p6", "p6_cross_encoder_full.csv", p6_rows(allP))
        old = pd.read_csv(RESX1 / "regen_check.csv") if (RESX1 / "regen_check.csv").exists() and only else None
        new = pd.DataFrame(chk); new.insert(0, "checked_utc", time.strftime("%F %H:%M", time.gmtime()))
        if old is not None: new = pd.concat([old[~old.study.isin(new.study)], new])
        new.to_csv(RESX1 / "regen_check.csv", index=False)


if __name__ == "__main__":
    fn = globals().get(CMD)
    if CMD.startswith("_") or not callable(fn): sys.exit(__doc__)
    fn(*ARGV[1:])
