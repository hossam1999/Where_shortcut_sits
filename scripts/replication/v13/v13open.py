"""v13 reference row (docs/PREREGISTRATION_V13.md §5): the official DermFM-Zero-Open linear probe, their linear_eval.py unchanged,
HAM and PAD at 100 %, from the pinned repository root.  One-time marker results/v13/scored/open.started.
    python v13open.py gate            (main venv; spawns their code with PYTHONPATH=src)
    python v13open.py fold <ds> <csv> <tag>   (secondary: one official-probe run on a given split CSV)"""
import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / "results/v13"; MARK = RES / "scored"; MARK.mkdir(parents=True, exist_ok=True)
REPO = Path("/workspace/third_party/DermFM-Zero"); OUT = Path("/workspace/data/v13/open"); OUT.mkdir(parents=True, exist_ok=True)
MODEL = "open_clip_hf-hub:redlessone/DermFM-Zero"
DATA = {"HAM": "data/linear_probe/HAM-official-7-lp/meta.csv", "PAD": "data/linear_probe/pad-lp/meta.csv"}
TABLE7 = {"HAM": 0.8955, "PAD": 0.8026}
ENV = {**os.environ, "HF_HOME": "/workspace/.hf_home", "HF_HUB_OFFLINE": "1", "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": "0",
       "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}


def their(csv, tag):
    od = OUT / tag; od.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "linear_probe/linear_eval.py", "--batch_size", "256", "--num_workers", "3", "--model", MODEL,
           "--csv_filename", f"{tag}_results.csv", "--output_dir", str(od), "--csv_path", str(csv), "--image_key", "image_path",
           "--percent_data", "1.0"]
    r = subprocess.run(cmd, cwd=REPO, env=ENV, capture_output=True, text=True); open(od / "log.txt", "w").write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0: print("FAILED", tag, r.stderr[-2000:], flush=True); sys.exit(1)
    res = pd.read_csv(od / f"{tag}_results.csv").iloc[-1].to_dict(); pred = pd.read_csv(od / f"{Path(csv).stem}.csv")
    return res, pred


def gate():
    m = MARK / "open.started"
    if m.exists(): sys.exit(f"refusing: {m} exists")
    m.write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())); rows = []
    for ds, csv in DATA.items():
        res, pred = their(csv, f"open_{ds}"); pred.to_csv(OUT / f"open_{ds}_pred.csv", index=False)
        acc = float(res["ACC"]); n = len(pred); t = TABLE7[ds]
        rows.append({"dataset": ds, "table7_acc": t, "their_code_acc": acc, "diff": acc - t, "diff_count": round(acc * n) - round(t * n),
                     "reproduced_0.05": abs(acc - t) <= 0.05, "their_code_wf1": float(res["W_F1"]), "their_code_bacc": float(res["BACC"]),
                     "their_code_auroc": float(res["AUROC"]), "n_test": n})
        print("V13_OPEN", rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "open_gate.csv", index=False); (MARK / "open.done").write_text(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))


if __name__ == "__main__":
    if sys.argv[1] == "gate": gate()
    else:
        res, pred = their(sys.argv[3], sys.argv[4]); pred.to_csv(OUT / f"{sys.argv[4]}_pred.csv", index=False); print("V13_FOLD", res, flush=True)
