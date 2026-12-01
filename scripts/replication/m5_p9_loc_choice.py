"""Machine 5, item 10 (A59 item 5): the SilverLining configuration for the location variant = the one with the highest 3-seed mean
clean-validation AUROC on pnu_spatial (selected `best_score` of their best.pth); if none completed three seeds, the best single-seed
one (labelled as such). Candidates: A49 (machine 3's committed gate file) and released defaults (runs on this machine). The A52
paper version is not run on pnu_spatial (A59). Prints "<cfg> <variant>" and writes the decision to decisions.jsonl.
"""
import glob, json, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
VAR = {"SLVR (Spatial)": "spatial", "SLVR (Spectral)": "spectral", "SLVR (Both)": "spectral_then_spatial"}
cand = []
g = json.loads((ROOT / "results/replication/silverlining/gate_pnu_spatial.json").read_text())
for m in g["per_method"]:
    if m["method"] in VAR:
        cand.append({"cfg": "a49", "variant": VAR[m["method"]], "n_seeds": int(m["n_seeds"]), "mean_val": float(m["val_sel"]),
                     "source": "gate_pnu_spatial.json (machine 3)"})
for v in VAR.values():
    vals = []
    for s in (10, 11, 12):
        d = glob.glob(f"/workspace/runs/rd/s{s}/pnu_spatial_slvr_{v}_erm_{s}_k*/best.pth")
        if d and Path(d[0]).with_name("test_counter.npz").exists():
            vals.append(float(torch.load(d[0], map_location="cpu", weights_only=False)["best_score"]))
    if vals:
        cand.append({"cfg": "rd", "variant": v, "n_seeds": len(vals), "mean_val": sum(vals) / len(vals), "source": "this machine"})
full = [c for c in cand if c["n_seeds"] == 3]
pool, label = (full, "3-seed mean") if full else (cand, "best single-seed (no configuration completed 3 seeds)")
best = max(pool, key=lambda c: c["mean_val"])
cfg = {"a49": "loc", "rd": "rdloc"}[best["cfg"]]
with open("/workspace/logs/p9m5/decisions.jsonl", "a") as f:
    f.write(json.dumps({"event": "location configuration (A59 item 5)", "chosen": best, "rule": label, "candidates": cand,
                        "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}) + "\n")
print(cfg, best["variant"])
