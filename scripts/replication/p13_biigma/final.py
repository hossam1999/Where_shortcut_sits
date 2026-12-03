"""P13 final stage (A63-P13): the frozen Baseline and BIIGMA-Net configurations, seeds 0-4, each trained on the 8,012 training
images and scored ONCE on the test set; futility (A59) after BIIGMA-Net seed 0; then arm a features and all arm heads.
Requires results/replication/biigma/calibration_frozen.json (written by calibrate.py).

    python scripts/replication/p13_biigma/final.py
"""
import json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = ROOT / "results/replication/biigma"
RUNS = Path("/workspace/data/p13/runs")
FUTILITY = 0.8220 - 0.25


def run(arch, cfg, seed, save):
    import time
    tag = f"final_{arch}_seed{seed}"
    rj = RUNS / tag / "result.json"
    lock = RUNS / f"{tag}.lock"
    while lock.exists() and not rj.exists():          # another process is training this run (engineering-only parallelism)
        time.sleep(60)
    if rj.exists():
        return json.load(open(rj))["result"]
    RUNS.mkdir(parents=True, exist_ok=True); lock.write_text("running")
    cmd = [sys.executable, str(HERE / "train.py"), "--arch", arch, "--mode", "final", "--batch", str(cfg["batch"]),
           "--select", cfg["select"], "--cw", cfg["cw"], "--seed", str(seed), "--tag", tag]
    if arch == "biigma":
        cmd += ["--aw", str(cfg["aw"])]
    if save:
        cmd += ["--save_model"]
    print("RUN", " ".join(cmd[2:]), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True)
    Path(f"/workspace/logs/p13_{tag}.log").write_text(out.stdout + out.stderr)
    res = json.loads([l for l in out.stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
    lock.unlink(missing_ok=True)
    print("FINAL", json.dumps(res), flush=True)
    return res


def baseline_only():
    fr = json.load(open(RES / "calibration_frozen.json"))
    for s in (0, 1, 2, 3, 4):
        run("baseline", fr["frozen_pipeline"], s, False)


def main():
    fr = json.load(open(RES / "calibration_frozen.json"))
    pipe, meth = fr["frozen_pipeline"], fr["frozen_method"]
    status = {"futility": None, "biigma": [], "baseline": []}
    r0 = run("biigma", meth, 0, True); status["biigma"].append(r0)
    if r0["macro_f1"] < FUTILITY:
        status["futility"] = f"failed by futility after 1 seed ({r0['macro_f1']:.4f} < {FUTILITY:.3f}); seeds 1-4 skipped"
    else:
        for s in (1, 2, 3, 4):
            status["biigma"].append(run("biigma", meth, s, True))
    for s in (0, 1, 2, 3, 4):
        status["baseline"].append(run("baseline", pipe, s, False))
    json.dump(status, open(RES / "final_runs.json", "w"), indent=1)
    for stage in ("a", "heads"):
        subprocess.run([sys.executable, str(HERE / "arms.py"), stage], check=True)
    subprocess.run([sys.executable, str(HERE / "compare.py")], check=True)
    print("FINAL_DONE", flush=True)


if __name__ == "__main__":
    baseline_only() if sys.argv[1:] == ["baseline"] else main()
