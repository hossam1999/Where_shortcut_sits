"""P9c freeze (A63-P9c): per setting, the calibration configuration closest to the published value (ties: the earlier one).
Writes results/replication/silverlining_p9c/frozen.json. Run once, after calibration, BEFORE any test score.
"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from calibrate import LOG, RES, TARGET

rows = [r for r in csv.DictReader(open(LOG)) if r["kind"] == "config"]
out = {"rule": "closest calibration counter-shortcut AUROC to the published value per setting (A63-P9c); reached = within 0.05",
       "n_configurations": len(rows), "settings": {}}
for st, tgt in TARGET.items():
    rs = [r for r in rows if r["setting"] == st]
    if not rs:
        continue
    b = min(rs, key=lambda r: (abs(float(r["calib_counter_auroc"]) - tgt), int(r["n"])))
    out["settings"][st] = {"cfg": {k: b[k] for k in ("block", "d_y", "ref", "db_select", "db_epochs")}, "config_n": int(b["n"]),
                           "calib_counter_auroc": float(b["calib_counter_auroc"]), "published": tgt,
                           "abs_gap": round(abs(float(b["calib_counter_auroc"]) - tgt), 4),
                           "reached": abs(float(b["calib_counter_auroc"]) - tgt) <= 0.05, "n_tried": len(rs)}
(RES / "frozen.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
