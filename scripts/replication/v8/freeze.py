"""Freeze a selected method: results/<m>/frozen.json = the selection (deterministic rule applied by v8dev / v9 / v10 select) plus the
commit hash of the code it was selected with. Pushed before any confirmation score of that method."""
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; m = sys.argv[1]; R = ROOT / "results" / m
sel = json.load(open(R / "selection.json")); head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if m == "v8":
    s = sel["selected"]; cfg = {k: s[k] for k in ("views", "encoders", "head", "tau", "eraser")}
    cfg["tau"] = None if cfg["head"] != "lr" else float(cfg["tau"]); cfg["mean_val_wf1"] = s["mean_val_wf1"]; cfg["config_id"] = s["config"]
elif m == "v9": cfg = {"lr": sel["lr"], "config_id": sel["selected"]}
else: cfg = {"config_id": sel["selected"]}
assert not (R / "frozen.json").exists(), "already frozen"
json.dump({"method": m, "config": cfg, "selection": sel, "code_commit": head, "frozen_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
           "confirmation_scores_existing_at_freeze": "none"}, open(R / "frozen.json", "w"), indent=1, default=str)
print("FROZEN", m, cfg, head)
