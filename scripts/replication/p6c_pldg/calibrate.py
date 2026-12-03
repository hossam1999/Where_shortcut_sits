"""P6c calibration (A63-P6c): fixed greedy order, <= 6 configurations, seed 0, score = ROC-AUC on the calibration set (split-2
images, never a split-1 test image); budget rule (calibration cut first). Resumable from the log.

    python scripts/replication/p6c_pldg/calibrate.py
Log: results/replication/pldg_p6c/calibration_log.csv
"""
import csv, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
RES = ROOT / "results/replication/pldg_p6c"; RES.mkdir(parents=True, exist_ok=True)
LOG = RES / "calibration_log.csv"
OUT = Path(os.environ.get("P6C_OUT", "/workspace/p6c/calib"))
D = Path(os.environ.get("P6C_DATA", "/workspace/data/p6c"))
TARGET, CAP_N, BUDGET, RATE = 0.714, 6, 15.0, 0.492
T0 = float(os.environ["P6C_CLOCK_START"])          # epoch seconds: P6c spend clock start (P9c pushed)
BASE = ("own", "global", "pooled")
ALT = ("mix", "perclass", "trap")
FIELDS = ["n", "utc", "c1_prompt", "c2_cluster", "c3_unit", "seed", "calib_auroc", "published", "abs_gap", "best_val_auroc",
          "validations", "steps", "hours", "spend_usd_after", "rule"]


def rows():
    return list(csv.DictReader(open(LOG))) if LOG.exists() else []


def spend():
    return (time.time() - T0) / 3600 * RATE


def plan(done):
    """done: list of (cfg tuple, score) in run order. Returns (cfg, rule) or None."""
    if any(abs(v - TARGET) <= 0.02 for _, v in done) or len(done) >= CAP_N:
        return None
    # author's decision 2026-12-03: calibration futility -- stop after 2 configurations if both are below 0.464 (0.25 under 0.714)
    if len(done) >= 2 and all(v < TARGET - 0.25 for _, v in done):
        return None
    seen = {c for c, _ in done}
    best = lambda: min(done, key=lambda kv: abs(kv[1] - TARGET))[0]
    steps = []
    steps.append(lambda: (BASE, "1: plain paper version (own prompt, global clustering, pooled unit)"))
    for k, name in ((0, "C1 = mixture prompt"), (1, "C2 = per-class clustering"), (2, "C3 = trap-bytecode unit")):
        def f(k=k, name=name):
            b = list(best()); b[k] = ALT[k]; return tuple(b), f"{k + 2}: best so far with {name}"
        steps.append(f)
    def s5():
        singles = [(c, v) for c, v in done[1:4]]
        two = sorted(singles, key=lambda kv: abs(kv[1] - TARGET))[:2]
        b = list(BASE)
        for c, _ in two:
            for k in range(3):
                if c[k] != BASE[k]:
                    b[k] = c[k]
        return tuple(b), f"5: the two closest single changes combined ({[c for c, _ in two]})"
    steps += [s5, lambda: (ALT, "6: all three non-default values")]
    i = len(done)
    while i < len(steps):
        cfg, rule = steps[i]()
        if cfg not in seen:
            return cfg, rule
        i += 1; done = done + [(cfg, dict(done)[cfg])]   # a repeated configuration is skipped (no re-run)
    return None


def run_hours_estimate(cfg):
    hs = [float(r["hours"]) for r in rows() if r["c3_unit"] == cfg[2]]
    if hs:
        return max(hs)
    return float(os.environ.get(f"P6C_EST_H_{cfg[2].upper()}", "3.0"))


def main():
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    while True:
        done = [((r["c1_prompt"], r["c2_cluster"], r["c3_unit"]), float(r["calib_auroc"])) for r in rows() if r["c1_prompt"] != "skipped"]
        nx = plan(done)
        if nx is None:
            say("calibration finished"); break
        cfg, rule = nx
        # budget rule (A63-P6c): calibration is cut first; keep room for 5 final runs of the most expensive unit tried
        final_h = 5 * max(run_hours_estimate(("", "", "pooled")) * 1.15, run_hours_estimate(cfg) * 1.15)
        proj = spend() + run_hours_estimate(cfg) * RATE + final_h * RATE
        if proj > BUDGET and done:
            say(f"skipped (budget): {cfg} projected US${proj:.2f} > {BUDGET}")
            with open(RES / "calibration_skipped.jsonl", "a") as f:
                f.write(json.dumps({"cfg": cfg, "rule": rule, "projected_usd": proj, "utc": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            break
        name = "_".join(cfg); o = OUT / f"{name}_s0"
        say(f"config {len(done) + 1}: {cfg} ({rule}); spend US${spend():.2f}")
        t = time.time()
        rc = subprocess.call([str(HERE / "run.sh"), "calib", "0", *cfg, str(o)])
        if rc != 0:
            rc = subprocess.call([str(HERE / "run.sh"), "calib", "0", *cfg, str(o) + "_retry"]); o = Path(str(o) + "_retry")
            if rc != 0:
                say(f"config {cfg} failed twice (crash) -> stop calibration"); break
        h = (time.time() - t) / 3600
        res = [json.loads(l) for l in open(o / "results.jsonl")]
        sc = subprocess.run(["/workspace/envs/pldg/bin/python", str(HERE / "score.py"), "--ckpt", str(o / "p6c.pkl"), "--csv",
                             str(D / "calib_bias_1.csv"), "--imfolder", str(D / "isic2019_plain") + "/", "--out", str(o / "calib_scores.csv.gz"),
                             "--tag", "calibration"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.environ.get("P6C_PLDG", "/workspace/ext/pldg")})
        auc = json.loads(sc.stdout.strip().splitlines()[-1])["auroc"]
        new = not LOG.exists()
        with open(LOG, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow({"n": len(done) + 1, "utc": time.strftime("%Y-%m-%d %H:%M:%S"), "c1_prompt": cfg[0], "c2_cluster": cfg[1], "c3_unit": cfg[2],
                        "seed": 0, "calib_auroc": round(auc, 4), "published": TARGET, "abs_gap": round(abs(auc - TARGET), 4),
                        "best_val_auroc": round(max(r.get("val_roc", 0) for r in res), 4) if res else "",
                        "validations": len(res), "steps": res[-1]["step"] if res else "", "hours": round(h, 3), "spend_usd_after": round(spend(), 3), "rule": rule})
        say(f"config {cfg}: calibration AUROC {auc:.4f} (target {TARGET}) in {h:.2f} h")


if __name__ == "__main__":
    main()
