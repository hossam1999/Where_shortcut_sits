"""P9c calibration (A63-P9c + addendum 1 + author's addendum 2). Fixed greedy order, <= 20 configurations in total, calibration
seed 0, score = counter-shortcut-half AUROC on the calibration pool (never a test image). Resumable: configurations already in the
log are not re-run. ERM benchmark checks first (logged, not configurations).

    /workspace/envs/slvr/bin/python scripts/replication/p9c_silverlining/calibrate.py
Log: results/replication/silverlining_p9c/calibration_log.csv ; run dirs under $P9C_OUT (default /workspace/p9c/calib).
"""
import csv, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import data as D
import train as T

ROOT = HERE.parents[2]
RES = ROOT / "results/replication/silverlining_p9c"; RES.mkdir(parents=True, exist_ok=True)
LOG = RES / "calibration_log.csv"
OUT = Path(os.environ.get("P9C_OUT", "/workspace/p9c/calib"))
TARGET = {"pnu_spatial": 0.93, "pnu_spectral": 0.97, "pnu_both": 0.94}
ERM_PUB = {"pnu_spatial": 0.02, "pnu_spectral": 0.70, "pnu_both": 0.02}
CAP = {"pnu_spatial": 6, "pnu_spectral": 7, "pnu_both": 7}
FIELDS = ["n", "utc", "setting", "kind", "block", "d_y", "ref", "db_select", "db_epochs", "seed", "calib_counter_auroc", "calib_clean_auroc",
          "published", "abs_gap", "debiaser_selected_epochs", "classifier_selected_epoch", "unions", "minutes", "rule"]


def rows():
    return list(csv.DictReader(open(LOG))) if LOG.exists() else []


def log_row(r):
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(r)


def key(c):
    return (c["block"], c["d_y"], c.get("ref", "-"), c["db_select"], str(c["db_epochs"]))


def done_cfgs(st):
    return {(r["block"], r["d_y"], r["ref"], r["db_select"], r["db_epochs"]): float(r["calib_counter_auroc"])
            for r in rows() if r["setting"] == st and r["kind"] == "config"}


def plan_next(st, done):
    """The registered greedy order: returns (cfg, rule) for the next configuration of setting st, or None."""
    tgt = TARGET[st]; spectral = st != "pnu_spatial"
    ref0 = "a52" if spectral else "-"
    hist = list(done.items())                      # insertion order = run order (log order)
    def best():
        return min(hist, key=lambda kv: abs(kv[1] - tgt))[0]
    if any(abs(v - tgt) <= 0.02 for _, v in hist) or len(hist) >= CAP[st]:
        return None
    # author's decision 2026-12-03 ("don't spend too much time on dead-end roads"): calibration futility -- a setting stops after 3
    # configurations if every one of them is more than 0.25 below its target (the A59 threshold)
    if len(hist) >= 3 and all(v < tgt - 0.25 for _, v in hist):
        return None
    steps = [lambda: (("code", "all", ref0, "best", "15"), "1: released block, D_y all, best clean-val, 15 epochs"),
             lambda: (("code", "all", ref0, "lowest", "15"), "2: C4 lowest clean-val"),
             lambda: (("code", "all", ref0, "last", "15"), "3: C4 last epoch")]
    def s4():
        c4 = min([kv for kv in hist[:3]], key=lambda kv: abs(kv[1] - tgt))[0][3]
        return ("code", "all", ref0, c4, "3"), f"4: C5 short phase (3 epochs) with best-so-far C4 = {c4}"
    def s5():
        b = best(); return (b[0], "shortcut", b[2], b[3], b[4]), f"5: best so far {b} with D_y = shortcut"
    def s6s():
        b = best(); return ("paper", b[1], b[2], b[3], b[4]), f"6: best so far {b} with the as-written block"
    def s6r():
        b = best(); return (b[0], b[1], "one_rule", b[3], b[4]), f"6: best so far {b} with C2 = one-rule"
    def s7():
        b = best(); return ("paper", b[1], b[2], b[3], b[4]), f"7: best so far {b} with the as-written block"
    steps += [s4, s5] + ([s6r, s7] if spectral else [s6s])
    i = len(hist)
    if i >= len(steps):
        return None
    cfg, rule = steps[i]()
    if cfg in done:                                 # a greedy step that repeats an earlier configuration: skip it (no re-run)
        done2 = dict(done); done2[cfg] = done[cfg]
        return ("skip", cfg, rule)
    return cfg, rule


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    say = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    n_cfg = sum(r["kind"] == "config" for r in rows())
    for st in TARGET:
        data = D.build(st, "calib")
        if not any(r["setting"] == st and r["kind"] == "erm_check" for r in rows()):
            info = T.run_erm(st, 0, "calib", str(OUT / f"{st}_erm_s0"), log=say, data=data)
            log_row({"n": "", "utc": time.strftime("%Y-%m-%d %H:%M:%S"), "setting": st, "kind": "erm_check", "block": "-", "d_y": "-",
                     "ref": "-", "db_select": "-", "db_epochs": "-", "seed": 0, "calib_counter_auroc": round(info["counter_auroc"], 4),
                     "calib_clean_auroc": round(info["clean_auroc"], 4), "published": ERM_PUB[st],
                     "abs_gap": round(abs(info["counter_auroc"] - ERM_PUB[st]), 4), "debiaser_selected_epochs": "",
                     "classifier_selected_epoch": info["classifier"]["selected_epoch"], "unions": "", "minutes": info["minutes"],
                     "rule": "ERM benchmark check (not a configuration)"})
            say(f"ERM {st}: {info['counter_auroc']:.4f}")
        skipped = set()
        while n_cfg < 20:
            done = done_cfgs(st)
            for s in skipped:
                done[s] = done.get(s)
            nx = plan_next(st, {k: v for k, v in done_cfgs(st).items()})
            if nx is None:
                break
            if nx[0] == "skip":
                say(f"{st}: step repeats {nx[1]} -> skipped"); break
            cfg_t, rule = nx
            cfg = dict(zip(["block", "d_y", "ref", "db_select", "db_epochs"], cfg_t))
            name = "_".join(cfg_t).replace("-", "na")
            say(f"{st} config {n_cfg + 1}: {cfg} ({rule})")
            info = T.run(st, cfg, 0, "calib", str(OUT / f"{st}_{name}_s0"), log=say, data=data)
            n_cfg += 1
            log_row({"n": n_cfg, "utc": time.strftime("%Y-%m-%d %H:%M:%S"), "setting": st, "kind": "config", **cfg, "seed": 0,
                     "calib_counter_auroc": round(info["counter_auroc"], 4), "calib_clean_auroc": round(info["clean_auroc"], 4),
                     "published": TARGET[st], "abs_gap": round(abs(info["counter_auroc"] - TARGET[st]), 4),
                     "debiaser_selected_epochs": "/".join(str(s["selected_epoch"]) for s in info["stages"]),
                     "classifier_selected_epoch": info["classifier"]["selected_epoch"],
                     "unions": json.dumps([s["union"] for s in info["stages"]]), "minutes": info["minutes"], "rule": rule})
            say(f"{st} config {n_cfg}: counter {info['counter_auroc']:.4f} (target {TARGET[st]}) in {info['minutes']} min")
    say("calibration finished")


if __name__ == "__main__":
    main()
