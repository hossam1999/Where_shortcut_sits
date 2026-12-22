"""A74 Step 3: selection on training + validation folds only (test rows are never handed to the selection code), then the freeze.
CPU, float64, 4 threads per fit, CUDA hidden.
    python lc_fit.py select HIBA 0     one dataset and fold (folds may run side by side) -> private select_fold0.json
    python lc_fit.py freeze            choices.json (settings, grids, failed settings, hashes, code commit); commit and push it before lc_score.py"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[v] = "4"
import json, subprocess, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lc
CODE = ("lc.py", "lc_prep.py", "lc_fit.py", "lc_score.py", "lc_report.py")


def stopped(ds):
    """Reason if a registered rule stopped the dataset before any fit, else None."""
    p = lc.PRIV / ds / "prep_place.json"
    if not p.exists(): return "preparation missing"
    return None if json.load(open(p))["support_ok"] else "insufficient support"


def select_fold(m, F, k):
    """All four classifiers of one fold.  Returns ({classifier: choice}, {classifier: grid})."""
    ch, grid = {}, {}
    for v, name in (("inside", "A1-in"), ("outside", "A1-out")): ch[name], grid[name] = lc.select_a1(m, F, k, v)
    for arm in ("T0", "T4"): ch[arm], grid[arm] = lc.select_t(m, F, k, arm)
    return ch, grid


def select(ds, k):
    s = stopped(ds)
    if s: sys.exit(f"{ds}: {s}")
    t0 = time.time(); m = lc.cpu_mods(); m.torch.set_num_threads(4); F = lc.load_feats(ds); ch, grid = select_fold(m, F, k)
    (lc.PRIV / ds / f"select_fold{k}.json").write_text(json.dumps({"dataset": ds, "fold": k, "choices": ch, "grid": grid, "seconds": round(time.time() - t0)}, indent=1, default=str))
    print("SELECT_DONE", ds, k, {a: {q: c.get(q) for q in ("alpha", "lambda", "C", "status", "n_failed_candidates")} for a, c in ch.items()}, f"{time.time() - t0:.0f}s", flush=True)


def git(*a): return subprocess.run(["git", *a], cwd=lc.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def freeze():
    code = [str((lc.HERE / f).relative_to(lc.ROOT)) for f in CODE]; dirty = git("status", "--porcelain", "--", *code)
    if dirty: sys.exit("commit the code first:\n" + dirty)
    if (lc.RES / "choices.json").exists(): sys.exit("choices.json exists; it is written once")
    out = {"study": "A74 LOC-CONF-20261222-v1", "frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "code_commit": git("rev-parse", "HEAD"), "code_sha256": {c: lc.sha_file(lc.ROOT / c) for c in code},
           "protocol_sha256": lc.sha_file(lc.DOC / "PROTOCOL.md"), "grids": {"A1": {"alpha": lc.ALPHAS, "C": lc.CS}, "T0": {"C": lc.CS}, "T4": {"lambda": [0.01, 0.1, 1.0], "C": lc.CS}},
           "ties": "smaller alpha / lambda, then smaller C; a failed setting is never chosen; an arm stops if more than half of its grid failed", "datasets": {}}
    for ds in lc.DATASETS:
        s = stopped(ds); pr = json.load(open(lc.PRIV / ds / "prep_place.json"))
        out["datasets"][ds] = {"status": s or "ok", "sha256": pr["sha256"]}
        if s: continue
        out["datasets"][ds].update(features_sha256=lc.feature_hashes(ds), table_sha256=lc.sha_file(lc.PRIV / ds / "table.csv"), folds=[json.load(open(lc.PRIV / ds / f"select_fold{k}.json")) for k in range(lc.K_FOLDS)])
        assert out["datasets"][ds]["features_sha256"] == json.load(open(lc.PRIV / ds / "prep_feats.json"))["sha256"], "features changed since extraction"
    lc.RES.mkdir(parents=True, exist_ok=True); (lc.RES / "choices.json").write_text(json.dumps(out, indent=1, default=str)); print("CHOICES_WRITTEN", lc.sha_file(lc.RES / "choices.json"), flush=True)


if __name__ == "__main__": select(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "select" else freeze()
