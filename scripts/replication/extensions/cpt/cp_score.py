"""A75 sections 5 and 6: freeze, one scoring, analysis.  The only file that opens sealed_test/.
    python cp_score.py check     every chosen checkpoint, reloaded, gives its recorded validation AUROC (validation images only; GPU)
    python cp_score.py freeze    choices.json (commit and push it next)
    python cp_score.py score     all test sets once, behind a start marker, only if the pushed choices.json is identical (GPU)
    python cp_score.py stats | verify | write | manifest     from the saved private predictions (CPU)"""
import os, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
STAGE = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
if STAGE in ("stats", "verify", "write", "manifest"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "4"
import importlib.util, json, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import cp_core as C
CHOSEN = "P"                                                                       # STATUS 2026-12-22 18:42: higher mean validation AUROC on split 5
RUNS = [(v, 5, s) for v in ("P", "C") for s in C.SEEDS] + [(CHOSEN, k, s) for k in (1, 2, 3, 4) for s in C.SEEDS]
CKPT = {"best": ("best", False), "within 50 epochs": ("best_early", False), "hue jitter": ("best", True)}      # version -> (checkpoint, jitter at test)
SEED, N_BOOT, MIN_VALID, PUBLISHED, GATE, STRICT = 20261223, 10_000, 9_900, 0.649, 0.05, 0.03; SHARED = C.PRIV / "stats"; PRED = C.PRIV / "scores" / "cpt_predictions.csv.gz"; T4P = C.PRIV / "t4" / "t4_predictions.csv.gz"
rdir = lambda v, k, s: C.PRIV / "runs" / f"{v}_split{k}_seed{s}"


def git(*a): return subprocess.run(["git", *a], cwd=C.ROOT, capture_output=True, check=True).stdout


def bench():
    p = C.ROOT / "scripts/extensions/multiclass_final/t4_kit/bench.py"; s = importlib.util.spec_from_file_location("t4b_bench", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def hue_factors(split, n): return np.random.default_rng([7503, split]).uniform(-0.2, 0.2, n)           # one fixed factor per test image, the same for every run


def load_run(model, path):
    import torch
    k = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for p, q in zip(model.trainable(), k["params"], strict=True): assert p.shape == q.shape; p.copy_(q.to(p.device))
    return k


def code_files(): return sorted((C.ROOT / "scripts/replication/extensions/cpt").glob("*.py"))


# ------------------------------------------------------------------ before the freeze (validation data only)
def check():
    import cp_train as T; T.precision(); m, _ = T.new(0, "cuda"); val = {}; out = {}
    for v, k, s in RUNS:
        if k not in val: val[k] = T.val_batch(C.TrainingData(k), "cuda")
        d = json.load(open(rdir(v, k, s) / "done.json")); assert (d["variant"], d["seed"], d["config"]) == (v, s, C.CFG)
        for n in ("best", "best_early"): load_run(m, rdir(v, k, s) / f"{n}.pt"); a = T.auroc(val[k][1], T.scores(m, val[k][0])); assert abs(a - d[n]["val_auroc"]) < 1e-9, (v, k, s, n, a, d[n]); out[f"{v}_split{k}_seed{s}|{n}"] = a
    (C.PRIV / "checkpoint_check.json").write_text(json.dumps(out, indent=1)); print("CHECK_DONE", len(out), "checkpoints reproduce their validation AUROC", flush=True)


def input_hashes():
    import hashlib; h = hashlib.sha256()
    for p in sorted((C.PRIV / "images").glob("*.png")): h.update(f"{p.stem} {C.sha_file(p)}\n".encode())
    return {"backbone_npz": C.sha_file(C.NPZ), "image_cache": h.hexdigest(), **{f"{f}/split{k}_{s}.csv": C.sha_file(C.PRIV / f / f"split{k}_{s}.csv") for k in C.SPLITS for f, s in (("trainval", "train"), ("trainval", "val"), ("sealed_test", "test"))}}


def freeze():
    C.RES.mkdir(parents=True, exist_ok=True); o = C.RES / "choices.json"; assert not o.exists() and not (C.RES / "scored").exists() and not PRED.exists()
    assert not git("status", "--porcelain", "--", *map(str, code_files()), str(C.DOC / "PROTOCOL.md")), "commit the code first"; chk = json.load(open(C.PRIV / "checkpoint_check.json")); acc = json.load(open(C.PRIV / "t4/acceptance.json")); assert acc["predictions_sha256"] == C.sha_file(T4P)
    runs = {}
    for v, k, s in RUNS:
        d = json.load(open(rdir(v, k, s) / "done.json")); q = {x: d[x] for x in ("variant", "seed", "status", "epoch", "step", "seconds", "events", "best", "best_early")}; assert all(q[n]["sha256"] == C.sha_file(rdir(v, k, s) / f"{n}.pt") and chk[f"{v}_split{k}_seed{s}|{n}"] for n in ("best", "best_early")); runs[f"{v}_split{k}_seed{s}"] = {"split": k, **q}
    m = {v: float(np.mean([runs[f"{v}_split5_seed{s}"]["best"]["val_auroc"] for s in C.SEEDS])) for v in "PC"}; assert CHOSEN == ("C" if m["C"] - m["P"] >= 1e-3 else "P")
    ch = {"study": "A75 CPT-20261222-v1", "frozen_utc": time.strftime("%F %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD").decode().strip(), "protocol_sha256": C.sha_file(C.DOC / "PROTOCOL.md"), "code_sha256": {str(c.relative_to(C.ROOT)): C.sha_file(c) for c in code_files()},
          "chosen_variant": CHOSEN, "mean_validation_auroc_split5": m, "settings_of_every_run": C.CFG, "runs": runs, "inputs_sha256": input_hashes(), "t4": acc, "bootstrap": {"seed": SEED, "draws": N_BOOT, "min_valid": MIN_VALID}, "gate": {"published": PUBLISHED, "limit": GATE, "strict": STRICT}}
    o.write_text(json.dumps(ch, indent=1)); print("FROZEN", ch["code_commit"], len(runs), "runs")


# ------------------------------------------------------------------ the one scoring
def start(marker):
    marker.parent.mkdir(parents=True, exist_ok=True)
    with open(marker, "x") as f: f.write(time.strftime("%F %T UTC", time.gmtime()) + "\n")


def pushed_choices():
    rel = (C.RES / "choices.json").relative_to(C.ROOT); git("fetch", "-q", "origin", C.BRANCH); assert git("show", f"FETCH_HEAD:{rel}") == (C.ROOT / rel).read_bytes(), "choices.json is not the pushed copy"
    ch = json.load(open(C.ROOT / rel)); assert ch["protocol_sha256"] == C.sha_file(C.DOC / "PROTOCOL.md") and all(C.sha_file(C.ROOT / f) == h for f, h in ch["code_sha256"].items()), "code or protocol changed"; return ch


def score():
    import torch, cp_data, cp_train as T; from PIL import Image
    ch = pushed_choices(); assert ch["inputs_sha256"] == input_hashes() and ch["t4"]["predictions_sha256"] == C.sha_file(T4P) and not PRED.exists(); assert set(ch["runs"]) == {f"{v}_split{k}_seed{s}" for v, k, s in RUNS}
    for v, k, s in RUNS: assert all(ch["runs"][f"{v}_split{k}_seed{s}"][n]["sha256"] == C.sha_file(rdir(v, k, s) / f"{n}.pt") for n in ("best", "best_early"))
    T.precision(); m, _ = T.new(0, "cuda"); sc = pd.read_csv(C.ROOT / "results/replication/cbdebug/cbdebug_scores.csv.gz"); PRED.parent.mkdir(exist_ok=True); start(C.RES / "scored" / "all_test_sets.started"); out = []
    for k in C.SPLITS:
        t = pd.read_csv(C.PRIV / f"sealed_test/split{k}_test.csv", dtype={"image": str}); assert len(t) == 618; cp_data.check_against_cbdebug(k, t, sc); im = [Image.open(C.PRIV / "images" / f"{i}.png").convert("RGB") for i in t.image]; hf = hue_factors(k, len(t))
        X = {False: torch.stack([C.eval_tensor(i) for i in im]).cuda(), True: torch.stack([C.eval_tensor(i, float(h)) for i, h in zip(im, hf)]).cuda()}
        for v, _, s in [r for r in RUNS if r[1] == k]:
            for ver, (n, jit) in CKPT.items(): load_run(m, rdir(v, k, s) / f"{n}.pt"); z = T.scores(m, X[jit]); assert np.isfinite(z).all(); out.append(pd.DataFrame({"variant": v, "split": k, "seed": s, "version": ver, "image": t.image, "label": t.label.astype(int), "logit_difference": z}))
    P = pd.concat(out); tmp = PRED.with_name("tmp_" + PRED.name); P.to_csv(tmp, index=False); os.replace(tmp, PRED); print("SCORED", len(P), "rows", C.sha_file(PRED), flush=True)


# ------------------------------------------------------------------ analysis (saved predictions only)
def at_half(y, s, thr):
    """Balanced accuracy, sensitivity, specificity; positive = score above thr (CPT: logit difference 0 is probability 0.5)."""
    y = np.asarray(y); h = np.asarray(s) > thr; se = float(h[y == 1].mean()); sp = float((~h[y == 0]).mean()); return {"balanced_accuracy": (se + sp) / 2, "sensitivity": se, "specificity": sp}


def wording(gate_passed, accepted, lo, hi, n_valid, diff):
    if not gate_passed: return "CPT was not reproduced"
    if not accepted: return "The paired comparison is unavailable"
    if n_valid < MIN_VALID: return "No verdict (too few valid draws)"
    return "T4 exceeded our reproduction of CPT on identical images" if lo > 0 else "Our reproduction of CPT exceeded T4" if hi < 0 else f"T4 and our reproduction of CPT were not separated (point difference {diff:+.3f})"


def analyse(P, T4, accepted, n=N_BOOT, seed=SEED, chosen=CHOSEN):
    """AUROC per seed, mean over seeds, then over splits.  One multinomial weight per unique image, shared across splits, seeds and methods (T4B's own weights function)."""
    sys.path.insert(0, str(C.ROOT / "src")); from wtss.stats import _WeightedAUC; from sklearn.metrics import roc_auc_score
    ref = {}; col = {}                                                             # column: (method, version, split, seed) -> scores in the row order of the split
    for (v, k, s, ver), g in P.groupby(["variant", "split", "seed", "version"], sort=False):
        assert g.image.is_unique; r = ref.setdefault(k, g[["image", "label"]].reset_index(drop=True)); assert (r.image.to_numpy() == g.image.to_numpy()).all() and (r.label.to_numpy() == g.label.to_numpy()).all(); col[(v, ver, k, s)] = g.logit_difference.to_numpy(float)
    for k in C.SPLITS: g = T4[T4.split == k].set_index("image").loc[ref[k].image]; assert len(g) == len(ref[k]) and (g.label.to_numpy() == ref[k].label.to_numpy()).all(); col[("T4", "best", k, 0)] = g.p1.to_numpy(float)
    ids = np.concatenate([ref[k].image for k in C.SPLITS]); y = np.concatenate([ref[k].label for k in C.SPLITS]).astype(int); assert pd.DataFrame({"i": ids, "y": y}).groupby("i").y.nunique().max() == 1; off = np.cumsum([0] + [len(ref[k]) for k in C.SPLITS]); sl = {k: slice(off[i], off[i + 1]) for i, k in enumerate(C.SPLITS)}
    f = {q: _WeightedAUC(ref[q[2]].label.to_numpy().astype(int), x) for q, x in col.items()}; D = {q: [] for q in col}
    for w in bench().weights(ids, n, seed):
        for q, fn in f.items(): D[q].append(fn(w[:, sl[q[2]]]))
    D = {q: np.concatenate(v) for q, v in D.items()}                               # entry 0 = the point estimate (unit weights)
    for q, x in col.items(): assert abs(D[q][0] - roc_auc_score(ref[q[2]].label, x)) < 1e-12
    seeds = lambda m, ver, k: np.mean([D[(m, ver, k, s)] for s in ([0] if m == "T4" else C.SEEDS)], 0); over = lambda m, ver, ks: np.mean([seeds(m, ver, k) for k in ks], 0); rows = []
    def add(kind, q, x, ci=True, **kw):
        b = x[1:]; b = b[np.isfinite(b)]; r = {"label": "*", "kind": kind, "quantity": q, "estimate": float(x[0])}
        if ci: r.update(lo95=float(np.quantile(b, .025)), hi95=float(np.quantile(b, .975)), n_valid=len(b))
        rows.append({**r, **kw}); return rows[-1]
    A = C.SPLITS; gate = seeds(chosen, "best", 5); dev = abs(float(gate[0]) - PUBLISHED); passed = dev <= GATE; diff = over("T4", "best", A) - over(chosen, "best", A)
    add("gate", f"CPT (variant {chosen}), split 5", gate, published=PUBLISHED, abs_difference=dev, result="passed" if passed else "failed", strict="passed" if dev <= STRICT else "failed")
    p = add("primary", "T4 - CPT, five splits", diff, ci=accepted); p["result"] = wording(passed, accepted, p.get("lo95"), p.get("hi95"), p.get("n_valid", 0), p["estimate"])
    add("mean", "CPT, five splits", over(chosen, "best", A)); add("mean", "T4, five splits", over("T4", "best", A), ci=accepted)
    for k in A: add("split", f"CPT, split {k}", seeds(chosen, "best", k)); add("split", f"T4, split {k}", seeds("T4", "best", k), ci=accepted); add("split", f"T4 - CPT, split {k}", seeds("T4", "best", k) - seeds(chosen, "best", k), ci=accepted)
    for k in A: ks = [j for j in A if j != k]; add("leave one split out", f"T4 - CPT without split {k}", over("T4", "best", ks) - over(chosen, "best", ks), ci=accepted)
    for v in ("P", "C"):
        for ver in CKPT: add("variant", f"variant {v}, split 5, {ver}", seeds(v, ver, 5))
    for ver in list(CKPT)[1:]: add("version", f"CPT, five splits, {ver}", over(chosen, ver, A)); add("version", f"T4 - CPT, five splits, {ver}", over("T4", "best", A) - over(chosen, ver, A), ci=accepted)
    per = [{"label": "*", "method": q[0] if q[0] == "T4" else f"CPT variant {q[0]}", "version": q[1], "split": q[2], "seed": q[3], "auroc": float(D[q][0]), **at_half(ref[q[2]].label, x, .5 if q[0] == "T4" else 0.0)} for q, x in col.items()]
    pf = pd.DataFrame(per)
    for m in (f"CPT variant {chosen}", "T4"):
        g = pf[(pf.method == m) & (pf.version == "best")].groupby("split")[["balanced_accuracy", "sensitivity", "specificity"]].mean().mean()
        for q, x in g.items(): rows.append({"label": "*", "kind": "at 0.5", "quantity": f"{'T4' if m == 'T4' else 'CPT'}, five splits, {q}", "estimate": float(x)})
    return {"rows": rows, "per_split_seed": per, "unique_images": int(len(set(ids))), "gate_passed": bool(passed), "t4_accepted": bool(accepted)}


def compute(): P = pd.read_csv(PRED, dtype={"image": str}); T4 = pd.read_csv(T4P, dtype={"image": str}); return analyse(P, T4, json.load(open(C.RES / "choices.json"))["t4"]["accepted"])


def stats(): o = SHARED / "stats.json"; o.parent.mkdir(exist_ok=True); assert not o.exists(); o.write_text(json.dumps(compute(), indent=1)); print("STATS_DONE")


def verify(): assert json.loads(json.dumps(compute())) == json.load(open(SHARED / "stats.json")), "differs"; print("IDENTICAL statistics recomputed from the saved predictions")


def write(out=None):
    out = Path(out or C.RES); S = json.load(open(SHARED / "stats.json")); ch = json.load(open(C.RES / "choices.json")); f = lambda r: f"{r['estimate']:.3f}" + (f" [{r['lo95']:.3f}, {r['hi95']:.3f}]" if r.get("lo95") is not None else ""); R = {r["quantity"]: r for r in S["rows"]}; per = pd.DataFrame(S["per_split_seed"])
    q = {n: ch["runs"].get(n) for n in ch["runs"]}; key = [None if m == "T4" else q[f"{m[-1]}_split{k}_seed{s}"] for m, k, s in zip(per.method, per.split, per.seed)]; ck = ["best_early" if v == "within 50 epochs" else "best" for v in per.version]
    for c, g in (("validation_auroc", lambda d, n: d[n]["val_auroc"]), ("checkpoint_epoch", lambda d, n: d[n]["epoch"]), ("no_solution_steps", lambda d, n: d["events"].get("no_solution", 0)), ("missing_group_steps", lambda d, n: d["events"].get("missing", 0)), ("minutes", lambda d, n: round(d["seconds"] / 60, 1))): per[c] = [np.nan if d is None else g(d, n) for d, n in zip(key, ck)]
    pd.DataFrame(S["rows"]).to_csv(out / "results.csv", index=False); per.to_csv(out / "per_split_seed.csv", index=False)
    cur = [{"variant": v, "split": k, "seed": s, **e} for v, k, s in RUNS for e in json.load(open(rdir(v, k, s) / "done.json"))["log"]]; pd.DataFrame(cur).to_csv(out / "validation_curves.csv", index=False); cp = f"CPT variant {CHOSEN}"; one = lambda m, v, k, s: per[(per.method == m) & (per.version == v) & (per.split == k) & (per.seed == s)].iloc[0]
    g = R[f"CPT (variant {CHOSEN}), split 5"]; md = ["### Gate and primary contrast\n", "| Label | Quantity | Estimate [95 % interval] | Result |", "|---|---|---|---|", f"| * | {g['quantity']}, mean of three seeds (published 0.649) | {f(g)} | gate {g['result']}; stricter 0.03 limit {g['strict']} |", f"| * | **{R['T4 - CPT, five splits']['quantity']}** | {f(R['T4 - CPT, five splits'])} | {R['T4 - CPT, five splits']['result']} |"]
    md += ["", "### AUROC per split\n", "| Label | Split | CPT seed 0 | seed 1 | seed 2 | CPT mean | T4 | T4 − CPT |", "|---|---|---|---|---|---|---|---|"] + [f"| * | {k} | " + " | ".join(f"{one(cp, 'best', k, s).auroc:.3f}" for s in C.SEEDS) + f" | {f(R[f'CPT, split {k}'])} | {f(R[f'T4, split {k}'])} | {f(R[f'T4 - CPT, split {k}'])} |" for k in C.SPLITS] + [f"| * | Mean | | | | {f(R['CPT, five splits'])} | {f(R['T4, five splits'])} | {f(R['T4 - CPT, five splits'])} |"]
    md += ["", "### Leave one split out\n", "| Label | Left out | T4 − CPT |", "|---|---|---|"] + [f"| * | {k} | {f(R[f'T4 - CPT without split {k}'])} |" for k in C.SPLITS]
    md += ["", "### Both variants on split 5 (mean of three seeds)\n", "| Label | Variant | Validation AUROC, seeds 0 / 1 / 2 | Test AUROC, seeds 0 / 1 / 2 | Test mean | Best within 50 epochs | With hue jitter at test |", "|---|---|---|---|---|---|---|"]
    for v in ("P", "C"): m = f"CPT variant {v}"; md.append(f"| * | {v} | " + " / ".join(f"{one(m, 'best', 5, s).validation_auroc:.3f}" for s in C.SEEDS) + " | " + " / ".join(f"{one(m, 'best', 5, s).auroc:.3f}" for s in C.SEEDS) + " | " + " | ".join(f(R[f"variant {v}, split 5, {ver}"]) for ver in CKPT) + " |")
    md += ["", "### CPT on five splits under the other two versions\n", "| Label | Version | CPT | T4 − CPT |", "|---|---|---|---|"] + [f"| * | {ver} | {f(R[f'CPT, five splits, {ver}'])} | {f(R[f'T4 - CPT, five splits, {ver}'])} |" for ver in list(CKPT)[1:]]
    md += ["", "### Decisions at 0.5 (mean of seeds, then splits)\n", "| Label | Method | Balanced accuracy | Sensitivity | Specificity |", "|---|---|---|---|---|"] + [f"| * | {m} | " + " | ".join(f"{R[f'{m}, five splits, {x}']['estimate']:.3f}" for x in ("balanced_accuracy", "sensitivity", "specificity")) + " |" for m in ("CPT", "T4")]
    b = per[(per.method != "T4") & (per.version == "best")]; md += ["", "### Every run\n", "| Label | Variant | Split | Seed | Best validation AUROC | At epoch | Test AUROC | No-solution steps | Missing-group steps | Minutes |", "|---|---|---|---|---|---|---|---|---|---|"] + [f"| * | {r.method[-1]} | {r.split} | {r.seed} | {r.validation_auroc:.3f} | {int(r.checkpoint_epoch)} | {r.auroc:.3f} | {int(r.no_solution_steps)} | {int(r.missing_group_steps)} | {r.minutes} |" for r in b.sort_values(["method", "split", "seed"], ascending=[False, True, True]).itertuples()] + [""]
    (out / "tables.md" if out != C.RES else SHARED / "tables.md").write_text("\n".join(md)); print("\n".join(md))


def manifest():
    ch = json.load(open(C.RES / "choices.json")); S = json.load(open(SHARED / "stats.json")); w = next(r for r in S["rows"] if r["kind"] == "primary")["result"]; j = {"study": ch["study"], "written_utc": time.strftime("%F %H:%M", time.gmtime()), "overall": w, "freeze_commit": git("log", "-1", "--format=%H", "--", str(C.RES / "choices.json")).decode().strip(), "code_commit": ch["code_commit"], "code_sha256": ch["code_sha256"], "protocol_sha256": ch["protocol_sha256"]}
    j.update(results_sha256={p.name: C.sha_file(p) for p in sorted(C.RES.glob("*.*")) if p.name != "manifest.json"}, start_marker=(C.RES / "scored/all_test_sets.started").read_text().strip(), private_sha256={"scores/cpt_predictions.csv.gz": C.sha_file(PRED), "t4/t4_predictions.csv.gz": C.sha_file(T4P)}, inputs_sha256=ch["inputs_sha256"])
    (C.RES / "manifest.json").write_text(json.dumps(j, indent=1)); print("MANIFEST", w)


if __name__ == "__main__": {"check": check, "freeze": freeze, "score": score, "stats": stats, "verify": verify, "write": write, "manifest": manifest}[STAGE](*sys.argv[2:])
