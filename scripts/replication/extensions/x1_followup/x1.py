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
EST = {"names": 0.1, "a10_extract": 4.0, "p1a": 1.5, "p1b": 3.0, "a10_score": 1.5, "a11_place": 0.3, "a11_extract": 2.5, "a11_score": 2.0, "a9_extract": 2.0, "a9_score": 1.5}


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


def gate(stage, hours):
    R._GATED.update(stage=stage, hours=float(hours)); lane = "gpu" if CMD in GPU_CMDS else "cpu"
    blk = lambda: R.queue_blockers(lane_pids=R.lane_gpu_pids() | x1_gpu_pids())
    b = blk()
    for _ in range(R.GPU_RECHECK_N):
        if not b or not all(str(x).startswith("GPU busy") for x in b): break
        time.sleep(R.GPU_RECHECK_S); b = blk()
    if b: print("BLOCKED", stage, *b, sep="\n  "); sys.exit(2)
    other = sum(R.lane_remaining_hours(l) for l in ("cpu", "gpu") if l != lane)
    o = _x1_lane("gpu" if lane == "cpu" else "cpu")
    if o: other += max(0.0, float(o.get("hours", 0)) - (time.time() - float(o.get("t0", time.time()))) / 3600)
    ok, info = R.budget_ok(hours, other_hours=other)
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
    def __init__(self, cfg, tag, root=None):
        root = root or PRIVX; z = np.load(root / "pd" / f"{tag}.npz"); kp = {str(k): i for i, k in enumerate(z["keys"])}; self.F = z["F"]
        nm = list(pd.read_csv(root / f"{tag}_names.csv").name.astype(str)); self.wi = {n: kp[str(cfg["wkey"](n))] for n in nm}; self.li = {n: i for i, n in enumerate(nm)}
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
            Bfull = [b[ix["test"]] for b in B]
            def fn(B=B, yy=yy, A=A, tr=tr, Bt=Bt, Bc=Bc, pk=pk, vb=vb, S=S, v=v, s=s, c7=c7, ids=ids, Bfull=Bfull):
                out = {}
                with p4.ref_threads(p4.A7_SCORE_THREADS):
                    for arm, mkh in _a_heads_plan(ds, v, s, S, c7):
                        if arm not in a_arms: continue
                        h = mkh(VFm, BlockProbe).fit([b[tr] for b in B], yy[tr], A[tr]); ref = _refs(ds, arm, S, v, ids, saved7, a3)
                        assert ref is not None and np.abs(h.predict_proba(Bfull)[:, 1] - ref).max() < 1e-9, (f"{study} head != scored head", ds, arm, v, S["split"])
                        out[f"{arm}|disc"] = h.predict_proba(Bt)[:, 1]; out[f"{arm}|clean"] = h.predict_proba(Bc)[:, 1]
                        for lab, (w4, l1) in vb.items(): out[f"{arm}|{lab}"] = h.predict_proba(p4.variant_blocks(Bt, pk, w4 + [l1]))[:, 1]
                return out, {}
            meta = {"protocol": R.proto_hash(), "features": X.hash_arrays(B, A, yy, vb), "split": X.hash_arrays(S["split_ids"], S["y_test"], S["groups_test"], S["pres_test"], ids, keep),
                    "config": X.hash_arrays(json.loads(json.dumps({"c7": c7.get("A7"), "arms": list(a_arms), "threads": p4.A7_SCORE_THREADS}, default=str)))}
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
            elif cross: [P.setdefault((parts[0], hv, parts[2] if parts[2] == "disc" else parts[2]), None) for hv in ()]; P.setdefault((parts[0], parts[1], parts[2]), []).append(a)
            else: P.setdefault((parts[0], parts[1], parts[2]), []).append(a)
    if cross:                                                                         # A11: position-free labels; the shared T-head sees each label once
        for arm in t_arms:
            for lab in getters:
                if (arm, "inside", lab) in P: P[(arm, "outside", lab)] = P[(arm, "inside", lab)]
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
    H, W = shape[:2]; x, y = xy; sx, sy = W / 224, H / 224
    return int(round(y * sy)), int(round(x * sx)), int(round((y + D224) * sy)), int(round((x + D224) * sx))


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

if __name__ == "__main__":
    fn = globals().get(CMD)
    if CMD.startswith("_") or not callable(fn): sys.exit(__doc__)
    fn(*ARGV[1:])
