"""P6c freeze (A63-P6c): the calibration configuration closest to 0.714 (ties: earlier). Run once, before any test score."""
import csv, json
from pathlib import Path
RES = Path(__file__).resolve().parents[3] / "results/replication/pldg_p6c"
rows = list(csv.DictReader(open(RES / "calibration_log.csv")))
b = min(rows, key=lambda r: (abs(float(r["calib_auroc"]) - 0.714), int(r["n"])))
out = {"cfg": {"c1": b["c1_prompt"], "c2": b["c2_cluster"], "c3": b["c3_unit"]}, "config_n": int(b["n"]), "calib_auroc": float(b["calib_auroc"]),
       "abs_gap": abs(float(b["calib_auroc"]) - 0.714), "reached": abs(float(b["calib_auroc"]) - 0.714) <= 0.05, "n_configurations": len(rows)}
(RES / "frozen.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
