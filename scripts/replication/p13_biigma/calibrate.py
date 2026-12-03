"""A68 calibration for P13 (A63-P13), order and stopping rules fixed before any calibration score (STATUS 2026-12-03).

Stage A (Baseline, target 0.7256 macro-F1 on the calibration set), in this order, stopping at the first configuration within
0.02 of the target (else all 8); the closest is frozen as the shared pipeline:
  A1 (32, last, dataset)  A2 (32, innerval, dataset)  A3 (32, last, batch)  A4 (32, innerval, batch)
  A5 (16, last, dataset)  A6 (16, innerval, dataset)  A7 (16, last, batch)  A8 (16, innerval, batch)
Stage B (BIIGMA-Net, target 0.8220): stage A's (batch, select, cw) with aw = 256 (B1), then aw = 1024 (B2); if the closest is
still > 0.05 from the target, re-open batch x select for the method only (cw fixed from A, aw = the closer of B1/B2) in the stage-A
order skipping pairs already run, then batch 8 (last, innerval); stop at the first configuration within 0.02 of the target or at
20 configurations in total. The configuration closest to 0.8220 is frozen.
Each configuration: seed 0, 100 epochs, scored once on the calibration set -> results/replication/biigma/calibration_log.csv.

    python scripts/replication/p13_biigma/calibrate.py
"""
import csv, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOG = ROOT / "results/replication/biigma/calibration_log.csv"
TB, TM = 0.7256, 0.8220
CAP = 20
FIELDS = ["tag", "stage", "arch", "batch", "select", "cw", "aw", "seed", "epochs", "selected_epoch", "macro_f1", "accuracy",
          "macro_recall", "macro_precision", "target", "abs_gap", "minutes"]


def done():
    if not LOG.exists():
        return []
    return list(csv.DictReader(open(LOG)))


def run_cfg(tag, stage, arch, batch, select, cw, aw):
    rows = done()
    for r in rows:
        if r["tag"] == tag:
            return r
    done_json = Path("/workspace/data/p13/runs") / f"calib_{tag}" / "result.json"
    if done_json.exists():                       # finished run not yet logged (e.g. after a restart): reuse, never retrain
        res = json.load(open(done_json))["result"]
    else:
        cmd = [sys.executable, str(HERE / "train.py"), "--arch", arch, "--mode", "calib", "--batch", str(batch), "--select", select,
               "--cw", cw, "--aw", str(aw), "--seed", "0", "--tag", f"calib_{tag}"]
        print("RUN", tag, " ".join(cmd[2:]), flush=True)
        out = subprocess.run(cmd, capture_output=True, text=True)
        Path("/workspace/logs").mkdir(exist_ok=True)
        Path(f"/workspace/logs/p13_calib_{tag}.log").write_text(out.stdout + out.stderr)
        res = json.loads([l for l in out.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    target = TB if arch == "baseline" else TM
    row = {"tag": tag, "stage": stage, "arch": arch, "batch": batch, "select": select, "cw": cw,
           "aw": aw if arch == "biigma" else "", "seed": 0, "epochs": 100, "selected_epoch": res["selected_epoch"],
           "macro_f1": round(res["macro_f1"], 4), "accuracy": round(res["accuracy"], 4),
           "macro_recall": round(res["macro_recall"], 4), "macro_precision": round(res["macro_precision"], 4),
           "target": target, "abs_gap": round(abs(res["macro_f1"] - target), 4), "minutes": res["minutes"]}
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print("LOGGED", json.dumps(row), flush=True)
    return row


def main():
    # Author's instruction 2026-12-03 ~21:15 UTC ("don't spend too much time on dead-end roads"), after A1-A3 were seen:
    # stage A stops after A4; stage B re-opens at most 2 further configurations.
    A_MAX = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--a-max=")), 8))
    B_EXTRA = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--b-extra=")), 18))
    LOG.parent.mkdir(parents=True, exist_ok=True)
    grid = [(32, "last", "dataset"), (32, "innerval", "dataset"), (32, "last", "batch"), (32, "innerval", "batch"),
            (16, "last", "dataset"), (16, "innerval", "dataset"), (16, "last", "batch"), (16, "innerval", "batch")]
    A = []
    for k, (b, s, c) in enumerate(grid[:A_MAX], 1):
        A.append(run_cfg(f"A{k}", "A", "baseline", b, s, c, 0))
        if abs(float(A[-1]["macro_f1"]) - TB) <= 0.02:
            break
    bestA = min(A, key=lambda r: abs(float(r["macro_f1"]) - TB))
    b0, s0, c0 = int(bestA["batch"]), bestA["select"], bestA["cw"]
    print("FROZEN_PIPELINE", bestA["tag"], b0, s0, c0, flush=True)
    n = len(A)
    B = [run_cfg("B1", "B", "biigma", b0, s0, c0, 256)]; n += 1
    if abs(float(B[-1]["macro_f1"]) - TM) > 0.02:
        B.append(run_cfg("B2", "B", "biigma", b0, s0, c0, 1024)); n += 1
    best = min(B, key=lambda r: abs(float(r["macro_f1"]) - TM))
    if abs(float(best["macro_f1"]) - TM) > 0.05:
        aw = int(best["aw"])
        extra = [(b, s) for (b, s, _) in grid if (b, s) != (b0, s0)]
        extra = list(dict.fromkeys(extra)) + [(8, "last"), (8, "innerval")]
        k = 3
        for (b, s) in extra[:B_EXTRA]:
            if n >= CAP:
                break
            B.append(run_cfg(f"B{k}", "B", "biigma", b, s, c0, aw)); n += 1; k += 1
            if abs(float(B[-1]["macro_f1"]) - TM) <= 0.02:
                break
    best = min(B, key=lambda r: abs(float(r["macro_f1"]) - TM))
    print("FROZEN_METHOD", json.dumps(best), flush=True)
    json.dump({"frozen_pipeline": bestA, "frozen_method": best, "n_configurations": n,
               "reached_0.05": abs(float(best["macro_f1"]) - TM) <= 0.05},
              open(LOG.parent / "calibration_frozen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
