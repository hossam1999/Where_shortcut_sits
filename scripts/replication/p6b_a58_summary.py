"""P6b A58 (EXPLORATORY, no verdict): summary of the recovered-trap-protocol PLDG runs. Reading fixed in A58: 5-seed mean within
0.05 of 0.714 -> "evidence the gap comes from the unreleased protocol"; otherwise "gap unexplained"."""
import glob, json, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results/replication/pldg/a58"; R = "/workspace/runs_a58"
rows = []
for s in range(5):
    d = f"{R}/pldg_a58_bias1_1_seed{s}"
    if not os.path.exists(f"{d}/pldg__test_bias_0_1.json"):
        continue
    v = [float(l.split("Val roc_auc: ")[1].split(" ")[0]) for l in open(f"{d}/out.txt") if l.startswith("Epoch")]
    rows.append({"seed": s, "test_bias_1_1": json.load(open(f"{d}/pldg__test_bias_1_1.json"))["roc_auc"],
                 "test_bias_0_1": json.load(open(f"{d}/pldg__test_bias_0_1.json"))["roc_auc"], "validations": len(v),
                 "best_val": max(v), "best_epoch": len(v) - 1 - v[::-1].index(max(v)),
                 "early_stopped": any("Early stopping" in l for l in open(f"{d}/out.txt"))})
t = np.array([r["test_bias_1_1"] for r in rows]); m = float(t.mean()) if len(t) else None
reg = json.loads((ROOT / "results/replication/pldg/gate.json").read_text())["1"] if (ROOT / "results/replication/pldg/gate.json").exists() else None
res = {"status": "EXPLORATORY (A58), no verdict; stopped by the author after %d of 5 seeds (A61)" % len(rows) if len(rows) < 5 else "EXPLORATORY (A58), no verdict", "n_seeds": len(rows), "runs": rows, "mean": m, "sd": float(t.std(ddof=1)) if len(t) > 1 else None,
       "target": 0.714, "distance": None if m is None else m - 0.714,
       "reading": None if m is None or len(rows) < 5 else ("evidence the gap comes from the unreleased protocol" if abs(m - 0.714) <= 0.05 else "gap unexplained"),
       "registered_mean": reg["mean"] if reg else None}
OUT.mkdir(parents=True, exist_ok=True); (OUT / "summary.json").write_text(json.dumps(res, indent=1))
md = ["# P6b A58 — PLDG with the recovered trap protocol (**EXPLORATORY**; no verdict, no gate; machine 4)" + (" — stopped after %d of 5 seeds (A61)" % len(rows) if len(rows) < 5 else ""), "",
      "Protocol (A58, recovered from the authors' `trap_train_ept.cpython-38.pyc`): epoch = int(min artifact-domain size / 26) = 13 "
      "steps at bias 1 (100 epochs = 1,300 steps, `--steps 1301`), class-balanced sampling over the pooled training set (batch 130), "
      "validation on `val_bias_1_1` once per epoch in that unit, patience 22, best-validation checkpoint, hard stop at epoch 105 (not "
      "reached within 1,301 steps), clustering at epochs 0 and 10 in that unit. Everything else = the registered P6b runs "
      "(PLDG's released method code). Patch: `third_party/pldg/a58_trap_protocol.patch`.", "",
      "| seed | test_bias_1_1 | test_bias_0_1 (clean) | validations | best val (epoch) | early stop |", "|---|---|---|---|---|---|"]
md += [f"| {r['seed']} | {r['test_bias_1_1']:.3f} | {r['test_bias_0_1']:.3f} | {r['validations']} | {r['best_val']:.4f} ({r['best_epoch']}) | {'yes' if r['early_stopped'] else 'no'} |" for r in rows]
if m is not None:
    md += ["", f"**Mean {m:.3f}" + (f" (SD {res['sd']:.3f})" if res['sd'] is not None else "") + f"; distance from 0.714: {m - 0.714:+.3f}.** "
           + (f"Pre-set reading (A58): **{res['reading']}**." if res["reading"] else f"**A58 stopped by the author after {len(rows)} of 5 seeds (A61): no reading is applied** (the A58 reading was defined for five seeds).")
           + (f" Registered P6b runs (A44): mean {reg['mean']:.3f}." if reg else "")]
(OUT / "summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
