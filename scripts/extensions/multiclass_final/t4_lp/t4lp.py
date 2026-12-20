"""T4-LP (local prototypes) on BCN20000, registration T4LP-20261220-v1. Private outputs only. Run from /workspace/wt_ext.
Stages:
    hashes                    exact (byte) duplicate groups for all BCN images (model-blind; used for grouping and sensitivity)
    dev --split rsK           Stage 1: rebuild T4-9 training features from the sealed T4LS state (no refit of LEACE / scaling),
                              fit the local map on feasible training triplets, fit plain / presence / location heads with the sealed
                              (C, lambda), predict validation only. No metric is printed.
    seal                      hash all 15 heads + maps + validation predictions before any comparative output
    screen --seal SHA         validation metrics for T4-9 and the three arms; rule.screen; writes screen.json
Stage 2 (paired BCN test evaluation) is implemented only if the screen passes (separate code, registered before use).
"""
import os, sys, json, time, hashlib, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ.setdefault(_k, "3")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/t4_ls_v1"); import t4ls as T          # trusted T4LS context, folds, feasibility, save/sha helpers
sys.path.insert(0, "/workspace/t4lp_v1"); import local_map as LP, rule as RULE
OUT = Path("/workspace/data/extensions/t4lp_v1"); REC = Path("/workspace/data/extensions/t4lp_v1_record")
REG = "T4LP-20261220-v1"; CAP, RATE, T0 = 26.0, 0.1865, 1797341493; END = 1797813000          # 2026-12-21 00:30 UTC
STAGE_H = {"hashes": 0.1, "dev": 0.8, "seal": 0.05, "screen": 0.2}
SPLITS = [f"rs{k}" for k in range(5)]; K = 9
T4LS_SEAL = "ade350425cf4284302e41c6f217519ba759e1fcb513f8300aa16f6d58b5edad6"
IMG = "/workspace/data/p26_panderm/bcn/BCN20000/images/"


def spend(): return (time.time() - T0) / 3600 * RATE
def log(rec):
    with open(REC / "run_log.jsonl", "a") as f: f.write(json.dumps({"utc": time.strftime("%F %T", time.gmtime()), **rec}) + "\n")
def guard(stage, remaining_h):
    f = remaining_h * RATE; s = spend(); ok = s + f + max(1.0, 0.15 * f) <= CAP and time.time() + STAGE_H[stage] * 3600 <= END
    log({"event": f"gate {stage}", "spend": round(s, 4), "forecast_usd": round(f, 3), "ok": ok})
    if not ok: raise SystemExit(f"blocked: budget/time gate for {stage}")
def marker(name):
    with open(OUT / f"{name}.started.json", "x") as f: json.dump({"t": time.strftime("%F %T", time.gmtime()), "registration": REG}, f)
save, sha = T.save, T.sha


def hashes():
    guard("hashes", 2.5); R, core, data, stages, Bm, Ad, common = T.ctx(); d = common.load_df(); names = d.image.astype(str).to_numpy()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex: h = list(ex.map(lambda n: sha(IMG + n), names, chunksize=64))
    save(OUT / "image_sha256.npz", {"image": np.asarray(names, dtype=str), "sha256": np.asarray(h, dtype=str)}); log({"event": "image hashes", "n": len(h), "unique": len(set(h))})


def groups_for(lesions, filehash):
    """Connected components of lesion IDs joined by identical image bytes (within the rows given)."""
    parent = {l: l for l in set(lesions)}
    def root(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    first = {}
    for h, l in zip(filehash, lesions):
        if h in first and root(first[h]) != root(l): parent[root(l)] = root(first[h])
        first.setdefault(h, l)
    return np.array([root(l) for l in lesions], dtype=str)


def dev(split):
    R, core, data, stages, Bm, Ad, common = T.ctx(); guard("dev", 2.5)
    k = int(split[2:]); d, F = T.folds(common); idx = F[k]; feas = T.feasibility(common, d)
    names = d.image.astype(str).to_numpy(); les = d.lesion_id.astype(str).to_numpy(); Y = d.label.to_numpy()
    test_names = set(names[idx["test"]]); _w0 = stages._w
    def _w_guarded(set_, keys, root=None):
        keys = list(map(str, keys)); assert not (set(keys) & test_names), "test image requested during development"; return _w0(set_, keys, root)
    stages._w = _w_guarded
    seal = json.loads((T.OUT / "seal.json").read_text()); assert sha(T.OUT / "seal.json") == T4LS_SEAL
    sp = T.OUT / f"state_{split}.npz"; assert sha(sp) == seal[split]["state_sha256"]
    z = dict(np.load(sp, allow_pickle=False)); C, lam = float(z["C"]), float(z["lam"])
    assert (C, lam) == (seal[split]["C"], seal[split]["lambda"])
    hz = np.load(OUT / "image_sha256.npz"); hmap = dict(zip(hz["image"], hz["sha256"]))
    data.cpu_leace(); core.assert_cpu(); marker(f"dev_{split}"); t0 = time.time()
    tr, va = idx["train"], idx["val"]; y = Y[tr]; good = feas[tr]
    orig, w, pairs = Bm.prepare(y, good)
    cl = stages._w("bcn", names[tr]); di = stages._w("bcnloc_inside", names[tr[good]]); do = stages._w("bcnloc_outside", names[tr[good]])
    X = Ad.transform([np.concatenate(t) for t in zip(cl, di, do)], z, core); del cl, di, do      # sealed T4LS LEACE + scaling, no refit
    Xv = Ad.transform(stages._w("bcn", names[va]), z, core)
    # provenance: sealed T4-9 head reproduces its recorded validation weighted F1
    ch = json.loads((T.OUT / f"choice_{split}.json").read_text())["choice"]
    wf_check = Bm.wf1(Y[va], Bm.predict(Xv, z["mat"])); assert abs(wf_check - ch["wf1"]) < 1e-9, "T4-9 provenance"
    G = groups_for(les[tr], [hmap[n] for n in names[tr]])
    st = LP.fit_from_t4(X, pairs, len(tr), G); LP.validate_state(st)
    vf = feas[va]
    Xvi = Ad.transform(stages._w("bcnloc_inside", names[va[vf]]), z, core); Xvo = Ad.transform(stages._w("bcnloc_outside", names[va[vf]]), z, core)
    out = {"ids": np.asarray(names[va], dtype=str), "y": Y[va].astype(int), "lesion": np.asarray(les[va], dtype=str), "val_feasible": vf,
           "T4-9": Bm.predict(Xv, z["mat"])}
    def margin(mat, A, B_):
        za = A @ mat[:-1] + mat[-1]; zb = B_ @ mat[:-1] + mat[-1]; dd = za - zb; dd -= dd.mean(1, keepdims=True); return float((dd ** 2).sum(1).mean() / (K - 1))
    rec = {"split": split, "C": C, "lambda": lam, "n_train": int(len(tr)), "n_triplets": int(len(pairs)), "train_groups": int(len(set(G))),
           "train_lesions": int(len(set(les[tr]))), "dup_merged_lesions": int(len(set(les[tr])) - len(set(G))),
           "presence_rho_pos": int((st["presence_rho"] > 0).sum()), "presence_rho_median": float(np.median(st["presence_rho"])),
           "location_rho_pos": int((st["location_rho"] > 0).sum()), "location_rho_median": float(np.median(st["location_rho"])),
           "t4_margin_in": margin(z["mat"], Xv[vf], Xvi), "t4_margin_out": margin(z["mat"], Xv[vf], Xvo), "arms": {}}
    save(OUT / f"map_{split}.npz", {k2: np.asarray(v) for k2, v in st.items()})
    for mode in LP.MODES:
        guard("dev", 1.5); t1 = time.time()
        aug = LP.extend(X, st, mode)
        mat, steps = Bm.fit(aug, y[orig], w, pairs, len(tr), K, C, lam); del aug
        Pv = Bm.predict(LP.extend(Xv, st, mode), mat); assert np.isfinite(Pv).all()
        out[mode] = Pv
        save(OUT / f"head_{split}_{mode}.npz", {"mat": mat, "C": np.array(C), "lam": np.array(lam), "mode": np.array(mode)})
        rec["arms"][mode] = {"n_iter": int(steps), "minutes": round((time.time() - t1) / 60, 2),
                             "margin_in": margin(mat, LP.extend(Xv[vf], st, mode), LP.extend(Xvi, st, mode)),
                             "margin_out": margin(mat, LP.extend(Xv[vf], st, mode), LP.extend(Xvo, st, mode))}
    save(OUT / f"valpred_{split}.npz", out)
    rec["minutes"] = round((time.time() - t0) / 60, 1); rec["t4_val_wf1_check"] = wf_check
    save(OUT / f"dev_{split}.json", rec); log({"event": f"dev {split} complete", "minutes": rec["minutes"], "n_iter": {m: rec["arms"][m]["n_iter"] for m in LP.MODES}})
    print(split, "done", rec["minutes"], "min", {m: rec["arms"][m]["n_iter"] for m in LP.MODES}, flush=True)


def seal():
    guard("seal", 0.5); files = sorted(p.name for p in OUT.iterdir() if p.suffix in (".npz", ".json") and not p.name.endswith("started.json"))
    need = {f"{a}_{s}{e}" for s in SPLITS for a, e in (("map", ".npz"), ("valpred", ".npz"), ("dev", ".json"))} | {f"head_{s}_{m}.npz" for s in SPLITS for m in LP.MODES}
    assert need <= set(files), sorted(need - set(files))
    save(OUT / "seal.json", {f: sha(OUT / f) for f in sorted(need)}); s = sha(OUT / "seal.json"); log({"event": "Stage-1 SEALED before comparative output", "seal_sha256": s}); print("seal sha256:", s)


def screen(seal_sha):
    from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
    guard("screen", 1.0); assert sha(OUT / "seal.json") == seal_sha; S = json.loads((OUT / "seal.json").read_text()); marker("screen")
    arms = ("T4-9",) + LP.MODES; tab = {a: [] for a in arms}; per = []
    for s in SPLITS:
        assert sha(OUT / f"valpred_{s}.npz") == S[f"valpred_{s}.npz"]; v = np.load(OUT / f"valpred_{s}.npz"); y = v["y"]; Yo = np.eye(K)[y]
        for a in arms:
            P = v[a]; pr = P.argmax(1)
            m = [f1_score(y, pr, average="weighted"), balanced_accuracy_score(y, pr), roc_auc_score(Yo, P, average="weighted"), average_precision_score(Yo, P, average="weighted")]
            tab[a].append(m)
            rc = [float(((pr == c) & (y == c)).sum() / max((y == c).sum(), 1)) for c in range(K)]
            per.append({"split": s, "arm": a, "wf1": m[0], "bacc": m[1], "auroc_w": m[2], "aupr_w": m[3], "recall": rc,
                        "changed_vs_t4": int((pr != v["T4-9"].argmax(1)).sum()), "fixed_vs_t4": int(((pr == y) & (v["T4-9"].argmax(1) != y)).sum()),
                        "broken_vs_t4": int(((pr != y) & (v["T4-9"].argmax(1) == y)).sum())})
    gate = RULE.screen(tab["location"], tab["T4-9"], tab["plain"], tab["presence"])
    res = {"registration": REG, "metric_order": ["wf1", "bacc", "auroc_w", "aupr_w"], "per_split": per,
           "means": {a: np.mean(tab[a], 0).tolist() for a in arms}, "screen": gate, "passed": bool(all(gate.values())),
           "dev": [json.loads((OUT / f"dev_{s}.json").read_text()) for s in SPLITS]}
    save(OUT / "screen.json", json.loads(json.dumps(res, default=float))); log({"event": "screen", "passed": res["passed"], "sha256": sha(OUT / "screen.json")})
    print(json.dumps({"means": res["means"], "screen": gate, "passed": res["passed"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["hashes", "dev", "seal", "screen"]); ap.add_argument("--split", choices=SPLITS); ap.add_argument("--seal")
    a = ap.parse_args(); REC.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    {"hashes": hashes, "seal": seal}.get(a.stage, lambda: None)()
    if a.stage == "dev": dev(a.split)
    if a.stage == "screen": screen(a.seal)
