"""P9c final runs (A63-P9c): the frozen configuration per setting, trained on the full 4,708 training images, seeds 10, 11, 12,
each scored ONCE on the setting's test_counter (counter-shortcut half = the gated metric; clean half beside). A test set is never
scored twice: a (setting, seed) with an existing run.json is skipped, never re-run. Futility (A59): seed 10 > 0.25 below the
published value -> seeds 11, 12 skipped. Writes per-image scores and gate.{json,md}.

    /workspace/envs/slvr/bin/python scripts/replication/p9c_silverlining/final.py
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import data as D
import train as T
from calibrate import RES, TARGET

OUT = Path(os.environ.get("P9C_FINAL", "/workspace/p9c/final"))
SEEDS = [10, 11, 12]


def main():
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    F = json.loads((RES / "frozen.json").read_text())
    ledger = RES / "final_ledger.jsonl"
    for st, fz in F["settings"].items():
        data = None
        for seed in SEEDS:
            d = OUT / f"{st}_s{seed}"
            if (d / "run.json").exists():
                say(f"{st} seed {seed}: already scored once -> not re-run"); continue
            if seed != 10:
                s10 = json.loads((OUT / f"{st}_s10" / "run.json").read_text())["counter_auroc"]
                if s10 < TARGET[st] - 0.25:
                    say(f"{st}: seed 10 = {s10:.4f} < {TARGET[st] - 0.25:.2f} -> seeds 11, 12 skipped (futility, A59)")
                    with open(ledger, "a") as f:
                        f.write(json.dumps({"setting": st, "seed": seed, "event": "skipped (futility after seed 10, A59)",
                                            "seed10": s10, "utc": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                    continue
            data = data or D.build(st, "final")
            say(f"{st} seed {seed}: frozen {fz['cfg']}")
            info = T.run(st, fz["cfg"], seed, "final", str(d), log=say, data=data)
            with open(ledger, "a") as f:
                f.write(json.dumps({"setting": st, "seed": seed, "cfg": fz["cfg"], "counter_auroc": info["counter_auroc"],
                                    "clean_auroc": info["clean_auroc"], "minutes": info["minutes"],
                                    "unions": [s["union"] for s in info["stages"]],
                                    "debiaser_selected_epochs": [s["selected_epoch"] for s in info["stages"]],
                                    "classifier_selected": [info["classifier"]["selected_epoch"], info["classifier"]["selected_clean_val_auroc"]],
                                    "utc": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            say(f"{st} seed {seed}: test counter-shortcut AUROC {info['counter_auroc']:.4f}, clean {info['clean_auroc']:.4f}")
    gate()


def gate():
    F = json.loads((RES / "frozen.json").read_text())
    rows, sc = [], []
    for st, fz in F["settings"].items():
        runs = {s: json.loads((OUT / f"{st}_s{s}" / "run.json").read_text()) for s in SEEDS if (OUT / f"{st}_s{s}" / "run.json").exists()}
        if not runs:   # author's decision 2026-12-04: final runs of a dead-end setting stopped before any test score
            rows.append({"setting": st, "cfg": fz["cfg"], "calibration_reached": fz["reached"], "calib_score": fz["calib_counter_auroc"],
                         "seeds": [], "per_seed": [], "mean": None, "sd": None, "clean_mean": None, "published": TARGET[st], "gap": None,
                         "within_0.05": False, "within_0.03": False, "status": "not run (final runs stopped by the author before any test score)"})
            continue
        for s in runs:
            sc.append(pd.read_csv(OUT / f"{st}_s{s}" / "scores.csv.gz"))
        v = np.array([r["counter_auroc"] for r in runs.values()]); c = np.array([r["clean_auroc"] for r in runs.values()])
        gap = float(v.mean() - TARGET[st]) if len(v) else float("nan")
        status = ("failed by futility after 1 seed (A59)" if len(v) == 1 else
                  ("pass" if abs(gap) <= 0.05 else "fail"))
        rows.append({"setting": st, "cfg": fz["cfg"], "calibration_reached": fz["reached"], "calib_score": fz["calib_counter_auroc"],
                     "seeds": sorted(runs), "per_seed": [round(x, 4) for x in v], "mean": float(v.mean()) if len(v) else None,
                     "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "clean_mean": float(c.mean()) if len(c) else None,
                     "published": TARGET[st], "gap": gap, "within_0.05": abs(gap) <= 0.05, "within_0.03": abs(gap) <= 0.03,
                     "status": status})
    if sc:
        pd.concat(sc).to_csv(RES / "scores_test_counter.csv.gz", index=False)
    (RES / "gate.json").write_text(json.dumps(rows, indent=1, default=str))
    L = ["# P9c — SilverLining, calibrated paper-version re-implementation: gate distance (A63-P9c)", "",
         "Counter-shortcut-half AUROC of test_counter (312 images), frozen configuration, seeds 10–12, each scored once. "
         "Gate distance |3-seed mean − published| vs 0.05 (also 0.03).", "",
         "| setting | frozen cfg (block, D_y, ref, db select, db epochs) | calibration (reached?) | seeds | mean ± SD | clean half | published | gap | 0.05 | 0.03 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["mean"] is None:
            c = r["cfg"]
            L.append(f"| {r['setting']} | {c['block']}, {c['d_y']}, {c['ref']}, {c['db_select']}, {c['db_epochs']} | uncalibrated | — | — | — | "
                     f"{r['published']} | — | — | — | {r['status']}"); continue
        c = r["cfg"]; sd = f" ± {r['sd']:.3f}" if r["sd"] is not None else ""
        cs = f"{r['calib_score']:.3f} ({'yes' if r['calibration_reached'] else 'no'})" if r["calib_score"] is not None else "uncalibrated (stopped by the author)"
        L.append(f"| {r['setting']} | {c['block']}, {c['d_y']}, {c['ref']}, {c['db_select']}, {c['db_epochs']} | {cs} "
                 f"| {', '.join(map(str, r['per_seed']))} | {r['mean']:.3f}{sd} | "
                 f"{r['clean_mean']:.3f} | {r['published']} | {r['gap']:+.3f} | {'pass' if r['within_0.05'] else 'fail'} | "
                 f"{'pass' if r['within_0.03'] else 'fail'} |" + ("" if r["status"] in ("pass", "fail") else f" {r['status']}"))
    (RES / "gate.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
