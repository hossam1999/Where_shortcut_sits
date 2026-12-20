"""T4-9-Z: T4-9 (unchanged objective, unbalanced, grid and selection as T4-9) on whole-image PanDerm-L blocks + PanDerm-L ring-zoom
blocks (v7 ring_zoom, CLS and mean), registration T4Z-20261220-v1. Derived from t4b9.py; only the input and arm names change. Private outputs only; no repo writes.
Run from /workspace/wt_ext.  Stages:
    audit                      lesion disjointness, E1 alignment, exact and near-duplicate audit (no labels used for anything else)
    dev --split NAME           NAME in released, rs0..rs4 (train + val only)
    seal                       seal the five selected states (sha256) before any test scoring
    score --seal SHA           score each test fold once with the sealed states
    eval                       crossed re-split x lesion bootstrap (10,000) + E1 FoldBoot check
    rebuild                    recompute eval from saved arrays; must match exactly
"""
import os, sys, json, time, hashlib, argparse, math
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "1")
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/workspace/wt_ext"); A8 = ROOT / "scripts/replication/extensions/a7_a8_pad"; KIT = Path("/workspace/t4_bench_kit/kit")
OUT = Path("/workspace/data/extensions/t4z_v1"); REC = Path("/workspace/data/extensions/t4z_v1_record"); FE = Path("/workspace/data/v7l_p1")
REG = "T4Z-20261220-v1"; CAP, RATE, T0 = 26.0, 0.1865, 1797341493; END = 1797811200          # 2026-12-21 00:00 UTC
SEED_X = 20261220; SEED_E1 = 20261215; B = 10000
STAGE_H = {"audit": 0.3, "dev": 0.8, "seal": 0.1, "score": 0.2, "eval": 0.5, "rebuild": 0.5}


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


SPL = ["released"] + [f"rs{k}" for k in range(5)]
POW = (0.0,)                     # unbalanced, exactly T4-9
K = 9


def splits(common):
    d = common.load_df(); fo = common.fold_ids(d)
    return d, {s: common.split_idx(d, fo, s) for s in SPL}


def e1_refs(d, idx, name):
    s = pd.read_csv(ROOT / "results/v7l_p1/e1_scores.csv.gz"); s = s[s.split == name]
    names = d.image.astype(str).to_numpy()[idx["test"]]; out = {}
    for arm in ("R0", "R7"):
        a = s[s.arm == arm].set_index("image"); assert a.index.is_unique and set(a.index) == set(names), f"E1 {arm} {name} rows"
        a = a.loc[names]; assert np.array_equal(a.label.to_numpy(), d.label.to_numpy()[idx["test"]])
        P = a[[f"p{c}" for c in range(K)]].to_numpy(float); assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-5); out[arm] = P
    return out


def t4_ref(d, idx, name):
    """Completed T4-9 predictions (read-only reference): released = T4B bcn.npz, rs = T4LS pred files."""
    names = d.image.astype(str).to_numpy()[idx["test"]]
    if name == "released":
        z = np.load("/workspace/data/extensions/t4_bench_v1/bcn.npz", allow_pickle=False); ids, P = z["ids"].astype(str), z["p"]
    else:
        z = np.load(f"/workspace/data/extensions/t4_ls_v1/pred_{name}.npz", allow_pickle=False); ids, P = z["ids"].astype(str), z["T4-9"]
    o = pd.Series(np.arange(len(ids)), index=ids); assert o.index.is_unique and set(o.index) == set(names)
    return P[o.loc[names].to_numpy()]


_Z = {}
def zoom_blocks(d, set_, names):
    """PanDerm-L ring-zoom view (v7.npy[:, 2048:] = CLS 1024 || mean 1024), clean or disc renders (rows of feasible images, feature_order order)."""
    if "order" not in _Z:
        fo = pd.read_csv(FE / "feature_order.csv").image.astype(str).to_numpy(); tab = pd.read_csv(FE / "disc_table.csv")
        assert np.array_equal(tab.image.astype(str).to_numpy(), fo) and int(tab.feasible.sum()) == 12131
        _Z["order"] = {n: i for i, n in enumerate(fo)}; feas_rows = np.flatnonzero(tab.feasible.to_numpy(bool)); _Z["frow"] = {fo[i]: j for j, i in enumerate(feas_rows)}
        _Z["bcn"] = np.load(FE / "v7.npy", mmap_mode="r"); _Z["bcnloc_inside"] = np.load(FE / "disc_inside_v7.npy", mmap_mode="r"); _Z["bcnloc_outside"] = np.load(FE / "disc_outside_v7.npy", mmap_mode="r")
        assert _Z["bcn"].shape == (12413, 4096) and _Z["bcnloc_inside"].shape == _Z["bcnloc_outside"].shape == (12131, 4096)
    names = list(map(str, names)); rows = [(_Z["order"] if set_ == "bcn" else _Z["frow"])[n] for n in names]
    F = np.asarray(_Z[set_][rows][:, 2048:], np.float64); assert np.isfinite(F).all()
    return [F[:, :1024], F[:, 1024:]]


def feats(stages, set_, names):
    return list(stages._w(set_, names)) + zoom_blocks(None, set_, names)


def transform6(blocks, state, core, train=False):
    """adapters.transform generalised to 6 blocks (same LEACE map, per-block training standardisation + unit norm)."""
    z = np.concatenate(blocks, axis=1).astype(float, copy=False); cuts = np.cumsum([0] + [b.shape[1] for b in blocks])
    assert len(blocks) == 6 and np.array_equal(cuts, state["cuts"]), "block mismatch"
    z = z - ((z - state["mu"]) @ state["L"]) @ state["R"]; out = [z[:, i:j] for i, j in zip(cuts, cuts[1:])]
    h = core.PairHead(1.)
    if train:
        h.fit_stats(out)
        for j, (mu, sd) in enumerate(h.stats): state[f"mean{j}"] = mu; state[f"std{j}"] = sd
    else: h.stats = [(state[f"mean{j}"], state[f"std{j}"]) for j in range(6)]
    return h.features(out)


def t4b_ref(names, s):
    z = np.load(f"/workspace/data/extensions/t4b9_v1/pred_{s}.npz", allow_pickle=False); o = pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str))
    assert set(o.index) == set(names); return z["T4-9b"][o.loc[list(names)].to_numpy()]


def _bacc(y, P):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, P.argmax(1)))


def develop(Bm, Ad, common, stages, core, d, idx, feas, gate, save_trial):
    """Ad.develop_bcn with one change: class-balanced CE mass (power p in POW). Validation only.
    Selection: max mean(validation wF1, validation BACC); ties -> smaller p, smaller lambda, smaller C."""
    tr, va = idx["train"], idx["val"]; names = d.image.astype(str).to_numpy()
    y = d.label.iloc[tr].to_numpy(dtype=int); yv = d.label.iloc[va].to_numpy(dtype=int); good = feas[tr]
    orig, w, pairs = Bm.prepare(y, good)
    flags, missing = common.flags(d.iloc[tr])
    A = np.column_stack((np.arange(len(orig)) >= len(tr), flags[orig])).astype(int)
    used = common.eligible(A, y[orig]); assert 0 in used, "presence column ineligible"
    gate()
    cl = feats(stages, "bcn", names[tr]); di = feats(stages, "bcnloc_inside", names[tr[good]]); do = feats(stages, "bcnloc_outside", names[tr[good]])
    blocks = [np.concatenate(t) for t in zip(cl, di, do)]; del cl, di, do
    state = Ad.leace_state(np.concatenate(blocks, 1), y[orig], A[:, used])
    state.update(cuts=np.cumsum([0] + [b.shape[1] for b in blocks]), flags=np.asarray(used), missing=np.array(missing.sum()), n_triplets=np.array(len(pairs)))
    x = transform6(blocks, state, core, train=True); del blocks
    xv = transform6(feats(stages, "bcn", names[va]), state, core)
    nk = np.bincount(y, minlength=K).astype(float); trials = []; best = None
    for p in POW:
        cw = (len(y) / (K * nk)) ** p; wp = w * cw[y[orig]]; wp *= len(tr) / wp.sum()
        for la, c in Bm.GRID:
            gate(); t = {"pow": p, "C": c, "lambda": la}; mat = None
            try:
                mat, steps = Bm.fit(x, y[orig], wp, pairs, len(tr), K, c, la)
                pv = Bm.predict(xv, mat); assert np.isfinite(pv).all()
                t.update(wf1=Bm.wf1(yv, pv), bacc=_bacc(yv, pv), n_iter=steps); t["score"] = t["wf1"]          # T4-9 rule: validation wF1
                rank = (-t["score"], la, c)
                if best is None or rank < best[0]: best = (rank, mat, t)
            except ArithmeticError as e:
                t.update(wf1=None, failed=str(e))
            trials.append(t); save_trial(t, mat)
    ok = [t for t in trials if t.get("wf1") is not None]
    assert len(ok) * 2 >= len(trials), "majority of fits failed"
    ch = best[2]; state.update(mat=best[1], C=np.array(ch["C"]), lam=np.array(ch["lambda"]), pow=np.array(ch["pow"]))
    return ch, trials, state


def dev(name):
    R, core, data, stages, Bm, Ad, common = ctx(); guard("dev", 2.5)
    d, F = splits(common); idx = F[name]; feas = feasibility(common, d); names = d.image.astype(str).to_numpy()
    test_names = set(names[idx["test"]]); seen = []; _w0 = stages._w
    def _w_guarded(set_, keys, root=None):                      # leakage guard: development never touches the test partition
        keys = list(map(str, keys)); assert not (set(keys) & test_names), "test image requested during development"; seen.append(len(keys)); return _w0(set_, keys, root)
    stages._w = _w_guarded
    data.cpu_leace(); core.assert_cpu(); marker(f"dev_{name}"); t = time.time()
    def save_trial(tr, mat):
        f = OUT / "trials" / f"{name}_p{tr['pow']}_l{tr['lambda']}_C{tr['C']}"; f.parent.mkdir(exist_ok=True)
        save(Path(str(f) + ".json"), tr)
        if mat is not None: save(Path(str(f) + ".npz"), {"mat": mat})
    choice, trials, state = develop(Bm, Ad, common, stages, core, d, idx, feas, lambda: guard("dev", 2.0), save_trial)
    save(OUT / f"state_{name}.npz", state)
    rec = {"split": name, "choice": choice, "trials": trials, "state_sha256": sha(OUT / f"state_{name}.npz"), "flags_used": np.asarray(state["flags"]).tolist(),
           "feature_requests": len(seen), "minutes": round((time.time() - t) / 60, 1)}
    save(OUT / f"choice_{name}.json", rec); log({"event": f"dev {name} complete", **{a: rec[a] for a in ("choice", "state_sha256", "flags_used", "minutes")}}); print(json.dumps(rec, indent=1))


def seal():
    guard("seal", 1.2)
    S = {s: json.loads((OUT / f"choice_{s}.json").read_text()) for s in SPL}
    for k, r in S.items(): assert sha(OUT / f"state_{k}.npz") == r["state_sha256"], k
    save(OUT / "seal.json", {k: {"state_sha256": r["state_sha256"], "pow": r["choice"]["pow"], "C": r["choice"]["C"], "lambda": r["choice"]["lambda"]} for k, r in S.items()})
    s = sha(OUT / "seal.json"); log({"event": "six states SEALED before scoring", "seal_sha256": s}); print("seal sha256:", s)


def score(seal_sha):
    R, core, data, stages, Bm, Ad, common = ctx(); guard("score", 1.0)
    assert sha(OUT / "seal.json") == seal_sha, "seal mismatch"; Sl = json.loads((OUT / "seal.json").read_text())
    d, F = splits(common); names = d.image.astype(str).to_numpy(); data.cpu_leace(); core.assert_cpu(); marker("score")
    for s in SPL:
        p = OUT / f"state_{s}.npz"; assert sha(p) == Sl[s]["state_sha256"]; te = F[s]["test"]
        with np.load(p, allow_pickle=False) as z:
            assert float(z["C"]) == Sl[s]["C"] and float(z["lam"]) == Sl[s]["lambda"] and float(z["pow"]) == Sl[s]["pow"]
            P = Bm.predict(transform6(feats(stages, "bcn", list(names[te])), z, core), z["mat"])
        ref = e1_refs(d, F[s], s); assert P.shape == (len(te), K) and np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-8)
        save(OUT / f"pred_{s}.npz", {"ids": np.asarray(names[te], dtype=str), "y": d.label.to_numpy()[te].astype(int),
                                     "lesion": np.asarray(d.lesion_id.astype(str).to_numpy()[te], dtype=str),
                                     "T4-9-Z": P, "R0": ref["R0"], "R7": ref["R7"], "T4-9": t4_ref(d, F[s], s), "T4-9b": t4b_ref(names[te], s)})
        print("scored", s, flush=True)
    log({"event": "score complete", **{f"pred_{s}": sha(OUT / f"pred_{s}.npz") for s in SPL}})


ARMS = ("T4-9-Z", "R0", "R7", "T4-9", "T4-9b"); MAIN = ("wf1", "bacc", "auroc_w", "aupr_w"); PRIMARY = "R0"


def _per_class(y, P, W):
    import torch
    Y = torch.nn.functional.one_hot(torch.as_tensor(y), K).double(); Pr = torch.nn.functional.one_hot(torch.as_tensor(P.argmax(1)), K).double()
    sup, tp, pp = W @ Y, W @ (Y * Pr), W @ Pr
    f1 = torch.where(sup + pp > 0, 2 * tp / (sup + pp).clamp(min=1e-300), torch.zeros_like(tp)); f1 = torch.where(sup > 0, f1, torch.full_like(f1, float("nan")))
    return {f"f1_{c}": f1[:, c] for c in range(K)}


def _metrics(boot, y, P, W):
    m = boot.metrics_w(y, P, W, which=MAIN); m.update(_per_class(y, P, W))
    return {k: v.cpu().numpy() for k, v in m.items() if k in MAIN or k.startswith(("recall_", "f1_"))}


def _summ(d_):
    ok = np.isfinite(d_); d = d_[ok]; r = {"valid": int(ok.sum())}
    if len(d) >= 0.99 * B: r.update(ci95=np.percentile(d, [2.5, 97.5]).tolist(), adj975=np.percentile(d, [1.25, 98.75]).tolist(), p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    else: r["interval_status"] = "insufficient valid draws"
    return r


def _block(boot, D, rng, crossed):
    """crossed: draw re-splits with replacement, then lesions within each; else lesions within the single split."""
    one = lambda z: torch_ones(len(z["y"]))
    point = {a: [_metrics(boot, z["y"], z[a], one(z)) for z in D] for a in ARMS}; names = list(point["R0"][0])
    pt = {a: {m: float(np.mean([p[m][0] for p in point[a]])) for m in names} for a in ARMS}
    n = len(D); acc = {a: {m: np.zeros(B) for m in names} for a in ARMS}
    pick = rng.integers(0, n, (B, n)) if crossed else np.zeros((B, 1), int)
    for j in range(pick.shape[1]):
        for k in range(n):
            rows = np.flatnonzero(pick[:, j] == k)
            if not len(rows): continue
            W = boot.lesion_weights(D[k]["lesion"], len(rows), rng)
            for a in ARMS:
                v = _metrics(boot, D[k]["y"], D[k][a], W)
                for m in names: acc[a][m][rows] += v[m] / pick.shape[1]
    arm_ci = {a: {m: _summ(acc[a][m]) | {"value": pt[a][m]} for m in names} for a in ARMS}
    con = {f"T4-9-Z - {b}": {m: {"diff": pt["T4-9-Z"][m] - pt[b][m], **_summ(acc["T4-9-Z"][m] - acc[b][m])} for m in names} for b in ("R0", "R7", "T4-9", "T4-9b")}
    per = [{"split": i, "arm": a, **{m: float(point[a][i][m][0]) for m in names}} for i in range(n) for a in ARMS]
    return {"points": pt, "per_split": per, "arm_intervals": arm_ci, "contrasts": con}


def torch_ones(n):
    import torch
    return torch.ones(1, n, dtype=torch.float64)


def evaluate():
    sys.path.insert(0, str(ROOT / "scripts/replication/v7l_p1")); import torch, boot; torch.set_num_threads(6); assert boot.DEV == "cpu"
    D = {s: dict(np.load(OUT / f"pred_{s}.npz", allow_pickle=False)) for s in SPL}
    for z in D.values(): assert len(set(z["ids"])) == len(z["ids"]) and set(z["y"]) == set(range(K))
    rng = np.random.default_rng(SEED_X)
    res = {"registration": REG, "draws": B, "seed": SEED_X, "primary_contrast": "T4-9-Z - R0 (PanDerm probe) weighted F1; pass rule in REGISTRATION.md",
           "released": _block(boot, [D["released"]], rng, False), "lesion_disjoint": _block(boot, [D[f"rs{k}"] for k in range(5)], rng, True)}
    return json.loads(json.dumps(res, default=float))


def run_eval():
    guard("eval", 0.6); marker("eval"); r = evaluate(); r["verdict"] = verdict(r); save(OUT / "eval.json", r); log({"event": "eval complete", "sha256": sha(OUT / "eval.json"), "verdict": r["verdict"]}); show(r); print(json.dumps(r["verdict"], indent=1))


def verdict(r):
    """Registered pass rule (all must hold)."""
    L, Rl = r["lesion_disjoint"], r["released"]; c = lambda E, b: E["contrasts"][f"T4-9-Z - {b}"]["wf1"]
    v = {"disjoint_vs_panderm_adj975_lower_gt_0": c(L, "R0").get("adj975", [-1])[0] > 0,
         "disjoint_vs_panderm_gain_ge_0.025": c(L, "R0")["diff"] >= 0.025,
         "disjoint_wf1_above_t4_9": c(L, "T4-9")["diff"] > 0,
         "released_vs_panderm_ci95_lower_gt_0": c(Rl, "R0").get("ci95", [-1])[0] > 0,
         "released_wf1_above_t4_9_minus_0.005": c(Rl, "T4-9")["diff"] >= -0.005,
         "valid_draws": all(c(E, b)["valid"] >= 9900 for E in (L, Rl) for b in ("R0", "T4-9"))}
    v["passed"] = all(v.values()); return v


def rebuild():
    guard("rebuild", 0.4); r = evaluate(); r["verdict"] = verdict(r); old = json.loads((OUT / "eval.json").read_text())
    same = json.dumps(r, sort_keys=True) == json.dumps(old, sort_keys=True); log({"event": "rebuild", "identical": same}); print("rebuild identical:", same)
    if not same: raise SystemExit("rebuild mismatch")


def show(r):
    for ev in ("released", "lesion_disjoint"):
        E = r[ev]; print("==", ev)
        for a in ARMS: print(" ", a, {m: (round(E["points"][a][m], 4), [round(x, 4) for x in E["arm_intervals"][a][m].get("ci95", [])]) for m in MAIN})
        for c, v in E["contrasts"].items(): print(" ", c, {m: (round(v[m]["diff"], 4), [round(x, 4) for x in v[m].get("ci95", [])], round(v[m].get("p", -1), 4)) for m in MAIN})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["dev", "seal", "score", "eval", "rebuild"]); ap.add_argument("--split", choices=SPL); ap.add_argument("--seal")
    a = ap.parse_args()
    {"seal": seal, "eval": run_eval, "rebuild": rebuild}.get(a.stage, lambda: None)()
    if a.stage == "dev": dev(a.split)
    if a.stage == "score": score(a.seal)
