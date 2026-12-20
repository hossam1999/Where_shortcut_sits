"""T4-9 on the five lesion-disjoint BCN20000 re-splits (registration T4LS-20261220-v1). Private outputs only; no repo writes.
Run from /workspace/wt_ext.  Stages:
    audit                      lesion disjointness, E1 alignment, exact and near-duplicate audit (no labels used for anything else)
    dev --split k              T4-9 development on re-split k (train + val only; original six-setting grid; validation weighted F1)
    seal                       seal the five selected states (sha256) before any test scoring
    score --seal SHA           score each test fold once with the sealed states
    eval                       crossed re-split x lesion bootstrap (10,000) + E1 FoldBoot check
    rebuild                    recompute eval from saved arrays; must match exactly
"""
import os, sys, json, time, hashlib, argparse, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "3")
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/workspace/wt_ext"); A8 = ROOT / "scripts/replication/extensions/a7_a8_pad"; KIT = Path("/workspace/t4_bench_kit/kit")
OUT = Path("/workspace/data/extensions/t4_ls_v1"); REC = Path("/workspace/data/extensions/t4_ls_v1_record")
REG = "T4LS-20261220-v1"; CAP, RATE, T0 = 25.0, 0.1865, 1797341493; END = 1797793200          # 2026-12-20 19:00 UTC
SEED_X = 20261220; SEED_E1 = 20261215; B = 10000
STAGE_H = {"audit": 0.3, "dev": 0.5, "seal": 0.1, "score": 0.2, "eval": 0.5, "rebuild": 0.5}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def spend(): return (time.time() - T0) / 3600 * RATE


def guard(stage, remaining_h):
    """spend + forecast (all remaining work incl. closeout) + max(1, 15 %) <= cap, and before the fixed end."""
    f = remaining_h * RATE; s = spend(); ok = s + f + max(1.0, 0.15 * f) <= CAP and time.time() + STAGE_H[stage] * 3600 <= END
    log({"event": f"gate {stage}", "spend": round(s, 4), "forecast_usd": round(f, 3), "ok": ok})
    if not ok: raise SystemExit(f"blocked: budget/time gate for {stage}")


def log(rec):
    REC.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(REC / "run_log.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}) + "\n")


def save(path, obj):
    """Write-once (O_EXCL via link), like the kit."""
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "xb") as f:
        if path.suffix == ".json": f.write(json.dumps(obj, sort_keys=True, allow_nan=False, indent=1).encode())
        else:
            if any(np.asarray(v).dtype.hasobject for v in obj.values()): raise TypeError("object arrays forbidden")
            np.savez(f, **obj)
        f.flush(); os.fsync(f.fileno())
    os.link(tmp, path); tmp.unlink()


def marker(name):
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(OUT / f"{name}.started.json", "x") as f: json.dump({"t": time.strftime("%F %T", time.gmtime()), "registration": REG}, f)


def ctx():
    """A8 import context (CPU lane), kit modules unchanged."""
    sys.argv = [sys.argv[0], "t4ls"] + sys.argv[1:]
    sys.path.insert(0, str(A8)); sys.path.insert(0, str(KIT))
    import run as R, core, data, stages, bench as Bm, adapters as Ad
    for m in (R, core, data, stages): assert Path(m.__file__).resolve().parent == A8, "unexpected import"
    assert Path(Bm.__file__).resolve().parent == KIT and Path(Ad.__file__).resolve().parent == KIT
    import common
    assert Path(common.__file__).resolve() == ROOT / "scripts/replication/v7l_p1/common.py"
    return R, core, data, stages, Bm, Ad, common


def folds(common):
    d = common.load_df(); fo = common.fold_ids(d)
    return d, [common.split_idx(d, fo, f"rs{k}") for k in range(5)]


def feasibility(common, d):
    tab = pd.read_csv(common.FE / "disc_table.csv"); tab = tab.set_index("image").loc[d.image.astype(str)]
    assert tab.feasible.isin([0, 1, True, False]).all() and int(tab.feasible.sum()) == 12131
    return tab.feasible.to_numpy(bool)


def e1_refs(d, idx, k):
    s = pd.read_csv(ROOT / "results/v7l_p1/e1_scores.csv.gz"); s = s[s.split == f"rs{k}"]
    names = d.image.astype(str).to_numpy()[idx["test"]]; out = {}
    for arm in ("R0", "R7"):
        a = s[s.arm == arm].set_index("image"); assert a.index.is_unique and set(a.index) == set(names), f"E1 {arm} rs{k} rows"
        a = a.loc[names]
        assert np.array_equal(a.label.to_numpy(), d.label.to_numpy()[idx["test"]]) and np.array_equal(a.lesion_id.astype(str).to_numpy(), d.lesion_id.astype(str).to_numpy()[idx["test"]])
        P = a[[f"p{c}" for c in range(9)]].to_numpy(float); assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-5); out[arm] = P
    return out


# ------------------------------------------------------------------ audit
def audit():
    R, core, data, stages, Bm, Ad, common = ctx(); guard("audit", 3.0)
    d, F = folds(common); g = d.lesion_id.astype(str).to_numpy(); names = d.image.astype(str).to_numpy()
    rep = {"n_images": len(d), "splits": []}
    for k, idx in enumerate(F):
        S = {s: set(g[i]) for s, i in idx.items()}
        row = {"split": f"rs{k}", **{f"n_{s}": int(len(i)) for s, i in idx.items()},
               "lesion_cross_train_test": len(S["train"] & S["test"]), "lesion_cross_train_val": len(S["train"] & S["val"]), "lesion_cross_val_test": len(S["val"] & S["test"]),
               "classes_val": int(len(set(d.label.to_numpy()[idx["val"]]))), "classes_test": int(len(set(d.label.to_numpy()[idx["test"]]))),
               "image_overlap": int(len(set(idx["train"]) & set(idx["test"])) + len(set(idx["train"]) & set(idx["val"])) + len(set(idx["val"]) & set(idx["test"])))}
        e1_refs(d, idx, k); row["e1_rows_aligned"] = True; rep["splits"].append(row)
        assert row["lesion_cross_train_test"] == row["lesion_cross_train_val"] == row["lesion_cross_val_test"] == row["image_overlap"] == 0
    tests = np.concatenate([F[k]["test"] for k in range(5)]); rep["test_folds_disjoint"] = bool(len(tests) == len(set(tests)))
    # exact duplicates (file bytes), perceptual hash (pHash, Hamming <= 2 as cohort_groups), feature cosine >= 0.99 (clean PanDerm W)
    IMG = Path("/workspace/data/p26_panderm/bcn/BCN20000/images")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex: hs = list(ex.map(_hashes, [str(IMG / n) for n in names], chunksize=64))
    fsha = np.array([h[0] for h in hs]); ph = np.array([h[1] for h in hs], dtype=np.uint64)
    Z = np.concatenate(stages._w("bcn", list(names)), 1); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    pairs = {"exact": set(), "phash_le2": set(), "cos_ge_0.99": set()}
    _, inv = np.unique(fsha, return_inverse=True)
    for c in np.flatnonzero(np.bincount(inv) > 1):
        m = np.flatnonzero(inv == c); pairs["exact"] |= {(int(a), int(b)) for a in m for b in m if a < b}
    bits = np.unpackbits(ph.view(np.uint8).reshape(-1, 8), axis=1).astype(np.uint8)
    for s in range(0, len(d), 512):
        hd = (bits[s:s + 512, None, :] != bits[None, :, :]).sum(2); cs = Z[s:s + 512] @ Z.T
        for name, M in (("phash_le2", hd <= 2), ("cos_ge_0.99", cs >= 0.99)):
            a, b = np.nonzero(M); a = a + s; keep = a < b; pairs[name] |= set(zip(a[keep].tolist(), b[keep].tolist()))
    rep["duplicates"] = {}
    for name, P in pairs.items():
        P = np.array(sorted(P), dtype=int).reshape(-1, 2); same = g[P[:, 0]] == g[P[:, 1]] if len(P) else np.zeros(0, bool); cross = []
        for k, idx in enumerate(F):
            part = np.full(len(d), "", dtype=object)
            for s, i in idx.items(): part[i] = s
            pa, pb = part[P[:, 0]], part[P[:, 1]]
            x = (pa != pb) & (pa != "") & (pb != "") & ~same
            cross.append({"split": f"rs{k}", "cross_partition_pairs_different_lesion": int(x.sum()),
                          "involving_test": int((x & ((pa == "test") | (pb == "test"))).sum())})
        rep["duplicates"][name] = {"pairs": int(len(P)), "same_lesion": int(same.sum()), "different_lesion": int((~same).sum()), "by_split": cross}
    rep["note"] = "Descriptive only: no re-split, no exclusion (registered). pHash threshold as docs/DATA.md cohort_groups (<= 2)."
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700); save(OUT / "audit.json", rep); log({"event": "audit complete", "sha256": sha(OUT / "audit.json")})
    print(json.dumps(rep, indent=1, default=str)[:6000])


def _hashes(p):
    import imagehash
    from PIL import Image
    with Image.open(p) as im: ph = int(str(imagehash.phash(im)), 16)
    return sha(p), ph


# ------------------------------------------------------------------ development (validation only)
def dev(k):
    R, core, data, stages, Bm, Ad, common = ctx(); guard("dev", 2.5)
    d, F = folds(common); idx = F[k]; feas = feasibility(common, d); names = d.image.astype(str).to_numpy()
    test_names = set(names[idx["test"]]); seen = []
    _w0 = stages._w
    def _w_guarded(set_, keys, root=None):                      # leakage guard: development never touches the test fold
        keys = list(map(str, keys)); assert not (set(keys) & test_names), "test image requested during development"; seen.append(len(keys)); return _w0(set_, keys, root)
    stages._w = _w_guarded
    data.cpu_leace(); core.assert_cpu(); marker(f"dev_rs{k}"); t = time.time()
    def save_trial(tr, mat):
        f = OUT / "trials" / f"rs{k}_{tr['lambda']}_{tr['C']}"; f.parent.mkdir(exist_ok=True)
        save(f.with_suffix(".json"), tr)
        if mat is not None: save(f.with_suffix(".npz"), {"mat": mat})
    choice, trials, state = Ad.develop_bcn((d, idx, feas), common, stages, core, lambda: guard("dev", 2.0), save_trial)
    tr = idx["train"]; y = d.label.to_numpy()[tr]
    state.update(split=np.array(k), singletons_by_class=np.bincount(y[~feas[tr]], minlength=9), n_train=np.array(len(tr)), n_val=np.array(len(idx["val"])))
    save(OUT / f"state_rs{k}.npz", state)
    rec = {"split": f"rs{k}", "choice": choice, "trials": trials, "state_sha256": sha(OUT / f"state_rs{k}.npz"), "flags_used": np.asarray(state["flags"]).tolist(),
           "missing": int(state["missing"]), "n_triplets": int(state["n_triplets"]), "singletons_by_class": state["singletons_by_class"].tolist(),
           "feature_requests": len(seen), "minutes": round((time.time() - t) / 60, 1)}
    save(OUT / f"choice_rs{k}.json", rec); log({"event": f"dev rs{k} complete", **{a: rec[a] for a in ("choice", "state_sha256", "flags_used", "minutes")}}); print(json.dumps(rec, indent=1))


def seal():
    guard("seal", 1.5)
    S = {f"rs{k}": json.loads((OUT / f"choice_rs{k}.json").read_text()) for k in range(5)}
    for k, r in S.items(): assert sha(OUT / f"state_{k}.npz") == r["state_sha256"], k
    save(OUT / "seal.json", {k: {"state_sha256": r["state_sha256"], "C": r["choice"]["C"], "lambda": r["choice"]["lambda"]} for k, r in S.items()})
    s = sha(OUT / "seal.json"); log({"event": "five states SEALED before scoring", "seal_sha256": s}); print("seal sha256:", s)


# ------------------------------------------------------------------ score once
def score(seal_sha):
    R, core, data, stages, Bm, Ad, common = ctx(); guard("score", 1.3)
    assert sha(OUT / "seal.json") == seal_sha, "seal mismatch"; Sl = json.loads((OUT / "seal.json").read_text())
    d, F = folds(common); names = d.image.astype(str).to_numpy(); data.cpu_leace(); core.assert_cpu(); marker("score_r2")          # Correction A: first attempt crashed before saving (object dtype)
    for k in range(5):
        p = OUT / f"state_rs{k}.npz"; assert sha(p) == Sl[f"rs{k}"]["state_sha256"]
        te = F[k]["test"]
        with np.load(p, allow_pickle=False) as z:
            assert float(z["C"]) == Sl[f"rs{k}"]["C"] and float(z["lam"]) == Sl[f"rs{k}"]["lambda"]
            P = Bm.predict(Ad.transform(stages._w("bcn", list(names[te])), z, core), z["mat"])
        ref = e1_refs(d, F[k], k)
        assert P.shape == (len(te), 9) and np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-8)
        save(OUT / f"pred_rs{k}.npz", {"ids": np.asarray(names[te], dtype=str), "y": d.label.to_numpy()[te].astype(int), "lesion": np.asarray(d.lesion_id.astype(str).to_numpy()[te], dtype=str),
                                        "T4-9": P, "R0": ref["R0"], "R7": ref["R7"]})
        print("scored rs", k, flush=True)
    log({"event": "score complete", **{f"pred_rs{k}": sha(OUT / f"pred_rs{k}.npz") for k in range(5)}})


# ------------------------------------------------------------------ evaluation
ARMS = ("T4-9", "R0", "R7"); MAIN = ("wf1", "bacc", "auroc_w", "aupr_w")


def _per_class(y, P, W):
    import torch
    K = P.shape[1]; Y = torch.nn.functional.one_hot(torch.as_tensor(y), K).double(); Pr = torch.nn.functional.one_hot(torch.as_tensor(P.argmax(1)), K).double()
    sup, tp, pp = W @ Y, W @ (Y * Pr), W @ Pr
    f1 = torch.where(sup + pp > 0, 2 * tp / (sup + pp).clamp(min=1e-300), torch.zeros_like(tp)); f1 = torch.where(sup > 0, f1, torch.full_like(f1, float("nan")))
    return {f"f1_{c}": f1[:, c] for c in range(K)}


def _metrics(boot, y, P, W):
    m = boot.metrics_w(y, P, W, which=("wf1", "bacc", "auroc_w", "aupr_w")); m.update(_per_class(y, P, W))
    return {k: v.cpu().numpy() for k, v in m.items() if k in MAIN or k.startswith(("recall_", "f1_"))}


def evaluate():
    sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import torch, boot; torch.set_num_threads(3)
    assert boot.DEV == "cpu"
    D = [dict(np.load(OUT / f"pred_rs{k}.npz", allow_pickle=False)) for k in range(5)]
    for k, z in enumerate(D):
        assert len(set(z["ids"])) == len(z["ids"]) and set(z["y"]) == set(range(9))
    one = lambda z: torch.ones(1, len(z["y"]), dtype=torch.float64)
    point = {a: [_metrics(boot, z["y"], z[a], one(z)) for z in D] for a in ARMS}
    names = list(point["R0"][0])
    pt = {a: {m: float(np.mean([p[m][0] for p in point[a]])) for m in names} for a in ARMS}
    per_split = [{"split": f"rs{k}", "arm": a, **{m: float(point[a][k][m][0]) for m in names}} for k in range(5) for a in ARMS]
    # crossed re-split x lesion bootstrap: per replicate draw 5 re-splits with replacement, then lesions within each drawn re-split;
    # metric per drawn re-split, averaged; the same draws for every arm (paired)
    rng = np.random.default_rng(SEED_X); pick = rng.integers(0, 5, (B, 5)); acc = {a: {m: np.zeros(B) for m in names} for a in ARMS}
    for j in range(5):
        for k in range(5):
            rows = np.flatnonzero(pick[:, j] == k)
            if not len(rows): continue
            W = boot.lesion_weights(D[k]["lesion"], len(rows), rng)
            for a in ARMS:
                v = _metrics(boot, D[k]["y"], D[k][a], W)
                for m in names: acc[a][m][rows] += v[m] / 5
    def summ(diff, k2):
        ok = np.isfinite(diff); d = diff[ok]; r = {"valid": int(ok.sum()), "undefined": int((~ok).sum())}
        if len(d) >= 0.99 * B:
            r.update(ci95=np.percentile(d, [2.5, 97.5]).tolist(), p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
            if k2: r["adj975"] = np.percentile(d, [1.25, 98.75]).tolist()
        else: r["interval_status"] = "insufficient valid draws"
        return r
    arm_ci = {a: {m: summ(acc[a][m], False) | {"value": pt[a][m]} for m in names} for a in ARMS}
    contrasts = {f"T4-9 - {b}": {m: {"diff": pt["T4-9"][m] - pt[b][m], **summ(acc["T4-9"][m] - acc[b][m], m == "wf1")} for m in names} for b in ("R0", "R7")}
    # check: E1's own lesion FoldBoot (seed 20261215) must reproduce E1's stored R0 / R7 intervals; T4-9 contrasts beside
    FB = boot.FoldBoot([(z["y"], z["lesion"]) for z in D]); e1 = json.loads((ROOT / "results/v7l_p1/e1_arm_intervals.json").read_text())
    fb_iv = {a: FB.interval([z[a] for z in D]) for a in ("R0", "R7")}
    e1_check = {a: {m: {"stored": [e1[a][m]["lo"], e1[a][m]["hi"]], "recomputed": [fb_iv[a][m]["lo"], fb_iv[a][m]["hi"]],
                        "max_abs_diff": float(max(abs(e1[a][m]["lo"] - fb_iv[a][m]["lo"]), abs(e1[a][m]["hi"] - fb_iv[a][m]["hi"])))} for m in ("wf1", "bacc", "auroc_w", "aupr_w")} for a in ("R0", "R7")}
    fb_con = {f"T4-9 - {b}": {m: FB.contrast([z["T4-9"] for z in D], [z[b] for z in D])[m] for m in ("wf1", "bacc", "auroc_w", "aupr_w")} for b in ("R0", "R7")}
    res = {"registration": REG, "points": pt, "per_split": per_split, "crossed_bootstrap": {"draws": B, "seed": SEED_X, "arm_intervals": arm_ci, "contrasts": contrasts},
           "foldboot_check": {"seed": SEED_E1, "e1_interval_reproduction": e1_check, "contrasts_97_5": fb_con}}
    return json.loads(json.dumps(res, default=float))


def run_eval():
    guard("eval", 0.8); marker("eval_r2"); r = evaluate(); save(OUT / "eval.json", r); log({"event": "eval complete", "sha256": sha(OUT / "eval.json")})
    show(r)


def rebuild():
    guard("rebuild", 0.4); r = evaluate(); old = json.loads((OUT / "eval.json").read_text())
    same = json.dumps(r, sort_keys=True) == json.dumps(old, sort_keys=True); log({"event": "rebuild", "identical": same}); print("rebuild identical:", same)
    if not same: raise SystemExit("rebuild mismatch")


def show(r):
    P, Cn = r["points"], r["crossed_bootstrap"]
    for a in ARMS: print(a, {m: round(P[a][m], 4) for m in MAIN}, {m: [round(x, 4) for x in Cn["arm_intervals"][a][m].get("ci95", [])] for m in MAIN})
    for c, v in Cn["contrasts"].items(): print(c, {m: (round(v[m]["diff"], 4), [round(x, 4) for x in v[m].get("adj975", v[m].get("ci95", []))]) for m in MAIN})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["audit", "dev", "seal", "score", "eval", "rebuild"]); ap.add_argument("--split", type=int); ap.add_argument("--seal")
    a = ap.parse_args()
    {"audit": audit, "seal": seal, "eval": run_eval, "rebuild": rebuild}.get(a.stage, lambda: None)()
    if a.stage == "dev": dev(a.split)
    if a.stage == "score": score(a.seal)
