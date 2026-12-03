"""P6c final runs (A63-P6c): frozen configuration (results/replication/pldg_p6c/frozen.json, written by freeze.py before any test
score), split 1 unchanged, seeds 0-4; each best-validation checkpoint scored ONCE on test_bias_1_1 and once on test_bias_0_1 (clean
check). Futility (A59): seed 0 < 0.464 -> seeds 1-4 skipped. Writes gate.{json,md} and scores_test.csv.gz.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
RES = ROOT / "results/replication/pldg_p6c"
OUT = Path(os.environ.get("P6C_FINAL", "/workspace/p6c/final"))
D = Path(os.environ.get("P6C_DATA", "/workspace/data/p6c")); B = Path(os.environ.get("P6C_BISSOTO", "/workspace/ext/bissoto"))
TARGET = 0.714
ENV = {**os.environ, "PYTHONPATH": os.environ.get("P6C_PLDG", "/workspace/ext/pldg"), "WANDB_MODE": "disabled"}


def score(o, csv, tag):
    out = o / f"scores_{tag}.csv.gz"
    if out.exists():
        return json.loads((o / f"auroc_{tag}.json").read_text())["auroc"]
    r = subprocess.run(["/workspace/envs/pldg/bin/python", str(HERE / "score.py"), "--ckpt", str(o / "p6c.pkl"), "--csv", str(csv),
                        "--imfolder", str(D / "isic2019_plain") + "/", "--out", str(out), "--tag", tag], capture_output=True, text=True, env=ENV)
    j = json.loads(r.stdout.strip().splitlines()[-1]); (o / f"auroc_{tag}.json").write_text(json.dumps(j)); return j["auroc"]


def main():
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    fz = json.loads((RES / "frozen.json").read_text()); cfg = fz["cfg"]
    for s in range(5):
        o = OUT / f"seed{s}"
        if s > 0:
            s0 = json.loads((OUT / "seed0" / "auroc_test_bias_1_1.json").read_text())["auroc"]
            if s0 < TARGET - 0.25:
                say(f"seed 0 = {s0:.4f} < {TARGET - 0.25:.3f}: seeds 1-4 skipped (futility, A59)"); break
        if not (o / "p6c.pkl").exists() or not (o / "done").exists():
            say(f"seed {s}: training {cfg}")
            rc = subprocess.call([str(HERE / "run.sh"), "final", str(s), cfg["c1"], cfg["c2"], cfg["c3"], str(o)])
            if rc != 0:
                o2 = OUT / f"seed{s}_retry"
                rc = subprocess.call([str(HERE / "run.sh"), "final", str(s), cfg["c1"], cfg["c2"], cfg["c3"], str(o2)])
                if rc != 0:
                    say(f"seed {s}: failed (crash) twice"); continue
                o = o2
        a1 = score(o, B / "trap_sets/test_bias_1_1.csv", "test_bias_1_1"); a0 = score(o, B / "trap_sets/test_bias_0_1.csv", "test_bias_0_1")
        say(f"seed {s}: test_bias_1_1 {a1:.4f}, test_bias_0_1 {a0:.4f}")
    gate()


def gate():
    fz = json.loads((RES / "frozen.json").read_text()); rows, sc = [], []
    for s in range(5):
        for o in (OUT / f"seed{s}_retry", OUT / f"seed{s}"):
            if (o / "auroc_test_bias_1_1.json").exists():
                res = [json.loads(l) for l in open(o / "results.jsonl")]
                rows.append({"seed": s, "test_bias_1_1": json.loads((o / "auroc_test_bias_1_1.json").read_text())["auroc"],
                             "test_bias_0_1": json.loads((o / "auroc_test_bias_0_1.json").read_text())["auroc"],
                             "validations": len(res), "best_val": max(r.get("val_roc", 0) for r in res)})
                for t in ("test_bias_1_1", "test_bias_0_1"):
                    d = pd.read_csv(o / f"scores_{t}.csv.gz"); d["seed"] = s; sc.append(d)
                break
    v = np.array([r["test_bias_1_1"] for r in rows]); gap = float(v.mean() - TARGET) if len(v) else float("nan")
    g = {"cfg": fz["cfg"], "calibration": fz, "per_seed": rows, "mean": float(v.mean()) if len(v) else None,
         "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "clean_mean": float(np.mean([r["test_bias_0_1"] for r in rows])) if rows else None,
         "target": TARGET, "gap": gap, "within_0.05": abs(gap) <= 0.05, "within_0.03": abs(gap) <= 0.03,
         "status": "failed by futility after 1 seed (A59)" if len(v) == 1 else ("pass" if abs(gap) <= 0.05 else "fail")}
    (RES / "gate.json").write_text(json.dumps(g, indent=1, default=str))
    if sc:
        pd.concat(sc).to_csv(RES / "scores_test.csv.gz", index=False)
    L = ["# P6c — PLDG, calibrated paper-version re-implementation: gate distance (A63-P6c)", "",
         f"Frozen configuration {fz['cfg']} (calibration AUROC {fz['calib_auroc']:.4f}, reached = {fz['reached']}). test_bias_1_1 ROC-AUC, "
         "best-validation checkpoint, each seed scored once; clean check test_bias_0_1 beside.", "",
         "| seed | test_bias_1_1 | test_bias_0_1 | validations | best val |", "|---|---|---|---|---|"]
    L += [f"| {r['seed']} | {r['test_bias_1_1']:.4f} | {r['test_bias_0_1']:.4f} | {r['validations']} | {r['best_val']:.4f} |" for r in rows]
    if len(v):
        L += ["", f"**Mean {g['mean']:.4f}" + (f" (SD {g['sd']:.4f})" if g['sd'] else "") + f" vs 0.714: gap {gap:+.4f} → 0.05: "
              f"{'pass' if g['within_0.05'] else 'fail'}; 0.03: {'pass' if g['within_0.03'] else 'fail'}** ({g['status']})."]
    (RES / "gate.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
