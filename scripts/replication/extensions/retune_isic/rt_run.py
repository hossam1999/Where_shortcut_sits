"""A87, all steps (CPU, float64, CUDA hidden).
    python rt_run.py inventory                      reused files against their frozen hashes; SHA-256 of every image file (for byte-identical images)
    python rt_run.py reproduce <2018|2019>          training rows of the new loader = rows of the frozen loaders (5 splits); split 1 at the recorded settings against the committed predictions
    python rt_run.py select <bench> <split> <arm>   five-fold cross-validation on training rows, refit on all of them (N1, RW-all: at every C).  A guard forbids validation and test files
    python rt_run.py freeze | score | publish | stats | verify
RT_THREADS sets the threads of one process (default 4)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = os.environ.get("RT_THREADS", "4")
import json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import rt; lc, N, L, Q, cm, ROOT = rt.lc, rt.N, rt.L, rt.Q, rt.cm, rt.ROOT; import fc_run as A83; A77 = A83.A77; git, save = A77.git, A83.save
SEL, HEADS, RAW = rt.PRIV / "select", rt.PRIV / "heads", rt.PRIV / "scores"; TASKS = [(b, k, a) for b in rt.ARMS for k in rt.SPLITS for a in rt.ARMS[b]]; X = "scripts/replication/extensions/"
CODE = [X + f"retune_isic/{f}" for f in ("rt.py", "rt_run.py", "rt_report.py")]; REUSED = [X + f for f in ("combined_method/cm.py", "combined_method/cm_sets.py", "final_checks/fc.py", "final_checks/fc_run.py", "natural19/n19.py", "natural19/n19_run.py", "loc_confirm/lc.py", "a7_a8_pad/core.py", "a7_a8_pad/stages.py", "cpt/cp_score.py")]


def mods(): m = lc.cpu_mods(); m.torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); return m


def committed(f): return A83.committed(f)


# ------------------------------------------------------------------ step 1
def feature_files(): return {str(p): lc.sha_file(p) for b in rt.ARMS for p in [q[0] for q in rt.files(b, b == "2018").values()] + ([Q.W / f"crop/ISIC2018_{v}.npz" for v in rt.VIEWS] if b == "2018" else [])} | {str(p): lc.sha_file(p) for p in [N.PRIV / "table.csv", N.PRIV / "dl/ISIC_2019_Training_Metadata.csv"] + [Q.CBD / f"split{k}_train.csv" for k in rt.SPLITS] + [N.TRAPS / f"train_bias_1_{k}.csv" for k in rt.SPLITS]}


def inventory():
    now = feature_files(); old = {}
    for f in ("results/extensions/combined_method_20261223/choices.json", "results/extensions/final_checks_20261223/choices.json"): old.update(json.load(open(ROOT / f))["inputs_sha256"])
    key = lambda p: next((q for q in (p, f"combined_method/{Path(p).relative_to(Q.W)}" if str(p).startswith(str(Q.W)) else p) if q in old), None); same = {p: key(p) for p in now}; bad = [p for p, q in same.items() if q and old[q] != now[p]]; assert not bad, bad; new = [p for p, q in same.items() if not q]
    from concurrent.futures import ThreadPoolExecutor
    I = [(b, p) for b, d in rt.RAW.items() for p in sorted(d.glob("ISIC_*.jpg"))]; rt.PRIV.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as p: H = list(p.map(lambda q: lc.sha_file(q[1]), I))
    d = pd.DataFrame({"bench": [b for b, _ in I], "image": [p.stem for _, p in I], "sha256": H}); d["image"] = N.plain(d.image); d.to_csv(rt.PRIV / "file_sha256.csv", index=False)
    o = {"utc": time.strftime("%F %H:%M", time.gmtime()), "files_equal_to_the_hash_frozen_by_A83_or_A84": {p: now[p] for p in now if p not in new}, "files_without_an_earlier_hash_in_A83_or_A84": {p: now[p] for p in new}, "image_files_hashed": d.groupby("bench").size().to_dict(), "image_files_with_a_byte_identical_twin": {b: int(g.sha256.duplicated(keep=False).sum()) for b, g in d.groupby("bench")}}
    save(rt.RES / "inventory.json", o); print("INVENTORY_DONE", len(now) - len(new), "equal;", "no earlier hash:", new, o["image_files_hashed"], o["image_files_with_a_byte_identical_twin"])


def recorded(bench, k):
    """{arm: (setting, study)} as committed."""
    f = json.load(open(L.RES / "choices.json"))["selection"]["3"][f"{bench}_{k}"]["choices"]["RW-all"]["C"]
    if bench == "2019": c = json.load(open(N.RES / "choices.json"))["sets"][N.name("1", k)]["choices"]; return {"N0": (0.0, c["N0"]["C"]), "N1": (0.0, c["N1"]["C"]), "RW-all": (0.0, f)}
    c = json.load(open(ROOT / "results/extensions/hair_location_20261223/choices.json"))["sets"][f"cbd_split{k}"]["choices"]; t = Q.recorded("ISIC2018", k, "T4"); v = json.load(open(cm.RES / "choices.json"))["to_be_scored"][f"1|ISIC2018|{k}|T5"]; return {"N0": (0.0, c["N0"]["C"]), "N1": (0.0, c["N1"]["C"]), "RW-all": (0.0, f), "T4": (t["lambda"], t["C"]), "T5": (v["lambda"], v["C"])}


def old_rows(bench):
    """Committed predictions of the published classifiers on the reversed test."""
    if bench == "2019": d = pd.concat([A83.base3("2019"), L.fo.check_table(pd.read_csv(L.PRED / "part3_isic2019_traps.csv.gz", dtype={"image": str}, float_precision="round_trip")).query("model == 'RW-all'")]); return d[d.model.isin(["N0", "N1", "RW-all"])]
    t5 = pd.read_csv(cm.PRED / "part1_isic2018_traps.csv.gz", dtype={"image": str}, float_precision="round_trip"); return pd.concat([A83.base3("2018"), pd.read_csv(L.PRED / "part3_isic2018_traps.csv.gz", dtype={"image": str}, float_precision="round_trip").query("model == 'RW-all'"), t5])


def test_blocks(bench, images, crop):
    W = Q.Files(rt.files(bench, False), set(images)).w("clean", images)
    if crop: Z = np.asarray(Q.crops("ISIC" + bench, set(images))("clean", images), float); W = W + [Z[:, :1024], Z[:, 1024:]]
    return W


def reproduce(bench):
    m = mods(); T = []; arms = rt.ARMS[bench]
    for k in rt.SPLITS:
        R = rt.load(bench, k); F, _, _, _ = A83.trap_raw(m, bench, k); a = F["tr"]; assert (np.asarray(F["ids"])[a] == R["ids"]).all() and (F["y"][a] == R["y"]).all() and (F["nat"][a] == R["nat"]).all() and all(np.array_equal(p, q) for p, q in zip(F["clean"](a[:50]), R["clean"](np.arange(50)))), "training rows differ from the frozen loader"
        g = pd.Series(R["groups"]).value_counts(); T.append({"split": k, "training_images": len(R["ids"]), "melanomas": int(R["y"].sum()), "groups_with_more_than_one_image": int((g > 1).sum()), "largest_group": int(g.max())}); print("ROWS_EQUAL", bench, T[-1], flush=True)
    if bench == "2018": F, _ = Q.raw(m, "ISIC2018", 1, crop=True); R = rt.load(bench, 1, True, True); q = np.arange(40); assert all(np.array_equal(p, r) for v in lc.POS for p, r in zip(F["disc"](F["tr"][q], v), R["disc"](q, v))), "copies differ"
    d = old_rows(bench); d = d[d.split == 1]; out = []; rec = recorded(bench, 1)
    for a in arms:
        t0 = time.time(); R = rt.load(bench, 1, a in rt.TRIPLE, a == "T5"); g = d[d.model == a]; P, bad, _ = rt.refit(m, R, a, [rec[a]])[rec[a]]; assert bad is None; V = {a: P}
        if a == "T4":                                                       # the published T4 comes from stages.fit8
            S = Q.no_test(Q.full(m, "ISIC2018", 1)); S = m.St.a8_sets("cbd", raw=[S])[0]; h, tf, _ = m.St.fit8("T4", S, rec[a][1], rec[a][0]); V["T4 by stages.fit8"] = N.pack(h, tf)
        for n, P in V.items(): p = cm.predict(m, P, test_blocks(bench, g.image.tolist(), a == "T5"))[:, 1]; x, y = cm.auc(g.label, p), cm.auc(g.label, g.score); out.append({"benchmark": rt.BENCH[bench], "split": 1, "classifier": n, "lambda": rec[a][0], "C": rec[a][1], "committed": y, "refitted": x, "difference": x - y, "largest_difference_of_a_score": float(np.abs(p - g.score.to_numpy()).max()), "within_1e-6": abs(x - y) <= 1e-6}); print("REPRODUCED", out[-1], f"{time.time() - t0:.0f}s", flush=True)
    save(rt.RES / f"reproduction_{bench}.json", {"utc": time.strftime("%F %H:%M", time.gmtime()), "training_rows": T, "rows": out, "stop": any(abs(r["difference"]) > .005 for r in out)}); print("REPRODUCE_DONE", bench)


# ------------------------------------------------------------------ steps 3 and 4
def select(bench, k, arm):
    k = int(k); o = SEL / f"{bench}_{k}_{arm}.json"; assert (bench, k, arm) in TASKS and not o.exists() and not (rt.RES / "choices.json").exists(); t0 = time.time(); m = mods(); import data as Dt; Dt.p16_data(); rt.guard()
    R = rt.load(bench, k, arm in rt.TRIPLE, arm == "T5"); S, bad, rep = rt.cross_validate(m, R, arm, tick=lambda i: print(f"{bench} {k} {arm} fold {i} {time.time() - t0:.0f}s", flush=True)); out = {"benchmark": rt.BENCH[bench], "split": k, "arm": arm, "training_images": len(R["ids"]), "training_ids_sha256": lc.sha_text(R["ids"]), "groups_sha256": lc.sha_text(R["groups"]), "folds": rep, "scores": {f"{a}|{c}": v for (a, c), v in S.items()}, "failed_in_cross_validation": {f"{a}|{c}": v for (a, c), v in bad.items()}}
    H = rt.refit(m, R, arm, rt.SINGLE) if arm in rt.EVERY else {}; late = {}
    while True:                                                             # a setting whose refit fails is excluded, then the next best
        s = rt.choose(m, S, {**bad, **late})
        if s is None: break
        if s not in H: H.update(rt.refit(m, R, arm, [s]))
        if H[s][1] is None: break
        late[s] = "refit: " + H[s][1]
    HEADS.mkdir(parents=True, exist_ok=True); out["refits"] = {}
    for q, (P, mf, n) in H.items():
        f = f"{bench}_{k}_{arm}_{q[0]:g}_{q[1]:g}"
        if mf is None: np.savez(HEADS / f"{f}.npz", **P)
        out["refits"][f"{q[0]}|{q[1]}"] = {"head": f, "head_sha256": None if mf else lc.sha_file(HEADS / f"{f}.npz"), "failure": mf, "n_iter": n}
    out["choice"] = {"status": "failed: no usable setting"} if s is None else {"status": "ok", "lambda": s[0], "C": s[1], "score": S[s], **out["refits"][f"{s[0]}|{s[1]}"]}; out["seconds"] = round(time.time() - t0); save(o, out); print("SELECT_DONE", bench, k, arm, {q: out["choice"].get(q) for q in ("status", "lambda", "C", "score")}, "failed:", {**bad, **late}, f"{time.time() - t0:.0f}s; peak {A77.peak():.1f} GB", flush=True)


def test_inputs(): return {str(p): lc.sha_file(p) for p in [rt.PRED.parent / f for f in ("A75_cpt/isic2018_traps.csv.gz", "A77_natural19/isic2019_traps.csv.gz", "A79_hair_location/part_b_isic2018_traps.csv.gz", "A83_final_checks/part3_isic2018_traps.csv.gz", "A83_final_checks/part3_isic2019_traps.csv.gz", "A84_combined_method/part1_isic2018_traps.csv.gz")]}


def rel(D): return {(str(Path(p).relative_to(ROOT)) if str(p).startswith(str(ROOT)) else p): h for p, h in D.items()}


def freeze():
    o = rt.RES / "choices.json"; assert not o.exists() and not git("status", "--porcelain", "--", *CODE, *REUSED, str(rt.DOC / "PROTOCOL.md")), "commit the code first"; assert not any(json.load(open(rt.RES / f"reproduction_{b}.json"))["stop"] for b in rt.ARMS); S = {f"{b}|{k}|{a}": json.load(open(SEL / f"{b}_{k}_{a}.json")) for b, k, a in TASKS}
    for s in S.values():
        for q in s["refits"].values(): assert q["failure"] or lc.sha_file(HEADS / f"{q['head']}.npz") == q["head_sha256"]
    save(o, {"study": "A87 RETUNE-20261224-v1", "frozen_utc": time.strftime("%F %H:%M:%S", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": lc.sha_file(rt.DOC / "PROTOCOL.md"), "code_sha256": {c: lc.sha_file(ROOT / c) for c in (*CODE, *REUSED)}, "inputs_sha256": feature_files(), "committed_predictions_sha256": rel(test_inputs()), "folds": rt.FOLDS, "seed": rt.SEED, "grids": {"N0, N1, RW-all": {"C": rt.CS}, "T4, T5": {"lambda": cm.LAMS, "C": rt.CS}},
             "rule": "highest mean weighted AUROC of the five held-out folds; ties: smaller lambda, then smaller C; a setting that fails in a fold or in the refit is excluded", "selection": S}); print("FROZEN", len(S), "selections; failed settings:", sum(len(s["failed_in_cross_validation"]) + sum(bool(q["failure"]) for q in s["refits"].values()) for s in S.values()), "; not ok:", [q for q, s in S.items() if s["choice"]["status"] != "ok"])


def frozen():
    r = (rt.RES / "choices.json").relative_to(ROOT); git("fetch", "-q", "origin", rt.BRANCH); assert git("show", f"FETCH_HEAD:{r}") == (ROOT / r).read_bytes(), "choices.json is not the pushed copy"; c = json.load(open(ROOT / r))
    assert c["protocol_sha256"] == lc.sha_file(rt.DOC / "PROTOCOL.md") and all(lc.sha_file(ROOT / p) == h for p, h in c["code_sha256"].items()) and c["inputs_sha256"] == feature_files() and c["committed_predictions_sha256"] == rel(test_inputs()), "code, protocol or inputs changed after the freeze"; return c


def score():
    mk = rt.RES / "scored/all.started"; o = RAW / "scores.csv.gz"; assert not mk.exists() and not o.exists(), "already started once; not scored again"; c = frozen(); m = mods(); J = {}
    for q, s in c["selection"].items():
        b, k, a = q.split("|"); n = [(f"{a}, C={float(z.split('|')[1]):g}", r) for z, r in s["refits"].items() if a in rt.EVERY and not r["failure"]] + ([(a, s["choice"])] if s["choice"]["status"] == "ok" else [])
        for name, r in n: f = HEADS / f"{r['head']}.npz"; assert lc.sha_file(f) == r["head_sha256"]; J[(b, int(k), name)] = dict(np.load(f))
    A77.start(mk); out = []
    for b in rt.ARMS:
        d = A83.base3(b); d = d[d.model == "N0"]
        for k in rt.SPLITS:
            g = d[d.split == k]; im = g.image.tolist(); W = {4: test_blocks(b, im, False)}; W.update({6: test_blocks(b, im, True)} if b == "2018" else {})
            for (b2, k2, n), P in J.items():
                if (b2, k2) == (b, k): out.append(pd.DataFrame({"benchmark": b, "image": im, "split": k, "model": n, "label": g.label.to_numpy(), "score": cm.predict(m, P, W[len(P["mu_std"])])[:, 1], **({"group": g.group.to_numpy()} if b == "2019" else {})}))
    P = pd.concat(out, ignore_index=True); assert np.isfinite(P.score).all(); RAW.mkdir(parents=True, exist_ok=True); t = o.with_name("tmp_" + o.name); P.to_csv(t, index=False); os.replace(t, o); print("SCORED", len(P), "rows", lc.sha_file(o), flush=True)


FILES = {"2018": "isic2018_traps.csv.gz", "2019": "isic2019_traps.csv.gz"}


def publish():
    d = pd.read_csv(RAW / "scores.csv.gz", dtype={"image": str, "benchmark": str}, float_precision="round_trip"); M = {"script": CODE[1], "note": "settings chosen by five-fold cross-validation inside the training images (A87); 'N1, C=3' is N1 at a fixed C", "files": {}}
    for b, f in FILES.items():
        q = d[d.benchmark == b].assign(study="A87", train_condition="unmodified" if b == "2018" else "bias 1", test_condition="reversed test" if b == "2018" else "reversed test of the same bias"); q.loc[q.model.isin(["T4", "T5"]), "train_condition"] = "unmodified + disc inside + disc outside"; q = q[["image", "study", "split", "model", "train_condition", "test_condition", "label", "score"] + (["group"] if b == "2019" else [])]
        if b == "2019": q["group"] = q.group.astype(int)
        h = rt.fo.write_gz(rt.fo.check_table(q.reset_index(drop=True)), rt.PRED / f); M["files"][f] = {"rows": len(q), "images": int(q.image.nunique()), "columns": list(q.columns), "sha256": h, "bytes": (rt.PRED / f).stat().st_size}; print("PUBLISHED", f, M["files"][f])
    (rt.PRED / "manifest.json").write_text(json.dumps(M, indent=1))


def compute(bench):
    f = FILES[bench]; assert rt.fo.sha(rt.PRED / f) == json.load(open(rt.PRED / "manifest.json"))["files"][f]["sha256"]; d = pd.read_csv(rt.PRED / f, dtype={"image": str}, float_precision="round_trip"); G = {((a.replace(", C=", " | C=") if ", C=" in a else f"{a} | new"), k, 0): g for (a, k), g in d.groupby(["model", "split"], sort=False)}; G.update({(f"{a} | old", k, 0): g for (a, k), g in old_rows(bench).groupby(["model", "split"], sort=False)})
    if bench == "2018": c = committed("A75_cpt/isic2018_traps.csv.gz"); v = json.load(open(ROOT / "results/extensions/cpt_20261222/choices.json"))["chosen_variant"]; c = c[(c.model == f"CPT variant {v}") & (c.test_condition == "best")]; G.update({("CPT | old", k, s): g for (k, s), g in c.groupby(["split", "train_condition"], sort=False)})
    r = rt.rows(bench, *(rt.draws_2018 if bench == "2018" else rt.draws_2019)(G)); print("done", bench, len(r), flush=True); return r


def write(out):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(2) as p: R = [r for q in p.map(compute, list(rt.ARMS), chunksize=1) for r in q]
    out.mkdir(parents=True, exist_ok=True); d = pd.DataFrame(R); s = d.kind.isin(["per split", "contrast per split"]); d[~s].dropna(axis=1, how="all").to_csv(out / "results.csv", index=False); d[s].dropna(axis=1, how="all").to_csv(out / "per_split.csv", index=False); save(out / "verdict.json", {**rt.verdict(R), "primary": [r for r in R if r["kind"] == "primary"]})


def stats(): assert not (rt.RES / "results.csv").exists(); write(rt.RES); print("STATS_DONE"); print((rt.RES / "verdict.json").read_text())


def verify():
    import tempfile
    with tempfile.TemporaryDirectory() as t: write(Path(t)); assert all((Path(t) / f).read_bytes() == (rt.RES / f).read_bytes() for f in ("results.csv", "per_split.csv", "verdict.json")), "differs"
    print("IDENTICAL results.csv, per_split.csv, verdict.json")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
