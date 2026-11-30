"""P8 DISC FAITHFULNESS gate (A46, A49; machine 3) — adapted from p8_gate.py (A32, A35, A37): per trap set, the test ROC-AUC of their run at the epoch with the highest
validation ROC-AUC (their run_expt.py: `curr_val_perf > best_val_perf`, so the first maximum), on DISC's 618-image test
part (A35); the 5-set means vs the paper (ERM 0.364, DISC 0.551; reproduced if both within 0.03).
A37 pre-specified reading: if the corrected ERM mean misses 0.364 by > 0.03, the gate is reported as failed with the
statement that the published numbers may carry the shared-cache bug of their released code; within 0.03, the match stands.
Reads only their run CSVs ($WTSS_DATA/disc/output/ISIC/{ERM,DISC}/*-trapset_id=k/{val,test}.csv); writes
$WTSS_DATA/results_push/results/replication/disc/gate.{json,md} (pushed by m2_push_results.sh).

    python scripts/replication/p8_gate.py
"""
import glob, json, os, sys
import numpy as np, pandas as pd

D = os.environ.get("WTSS_DATA", "/workspace/data")
PAPER = {"ERM": 0.364, "DISC": 0.551}
TOL = 0.05   # A38 (A46: also reported against 0.03)
from pathlib import Path
OUT = str(Path(__file__).resolve().parents[2] / "results/replication/disc")


def run(m, k):
    d = [x for x in glob.glob(f"{D}/disc/faith/output/ISIC/{m}/*-trapset_id={k}")
         if not os.path.basename(x).startswith("killed_")]   # runs killed by the OOM killer (2026-11-30 10:50) are never scored
    assert len(d) == 1, (m, k, d)
    v, t = pd.read_csv(f"{d[0]}/val.csv"), pd.read_csv(f"{d[0]}/test.csv")
    assert len(v) == len(t) == 100, (m, k, len(v), len(t))
    i = int(np.argmax(v.roc_auc.values))
    return {"method": m, "trapset": k, "best_epoch": int(v.epoch.iloc[i]), "val_auroc": float(v.roc_auc.iloc[i]),
            "test_auroc": float(t.roc_auc.iloc[i])}


def main():
    rows = [run(m, k) for m in ("ERM", "DISC") for k in (1, 2, 3, 4, 5)]
    df = pd.DataFrame(rows)
    res = {"per_set": rows}
    for m in ("ERM", "DISC"):
        x = df[df.method == m].test_auroc
        res[m] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "paper": PAPER[m],
                  "diff": float(x.mean() - PAPER[m]), "within": bool(abs(x.mean() - PAPER[m]) <= TOL), "within_0.03": bool(abs(x.mean() - PAPER[m]) <= 0.03)}
    res["gate_passed"] = res["ERM"]["within"] and res["DISC"]["within"]
    res["reading"] = ("A46 faithfulness gate PASSED: the published numbers are reproduced from the released code with one shared "
                      "--root_dir, i.e. they depend on the shared-cache bug; P8 becomes tier 1 with that caveat") if res["gate_passed"] else \
                     "A46 faithfulness gate FAILED: P8 stays second-tier; nothing else changes"
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/faithfulness_gate.json", "w"), indent=1)
    md = ["# P8 DISC faithfulness gate (A46, A49) — machine 3", "",
          "Their code and commands, ONE shared --root_dir in the order ERM 1-5 then DISC 1-5 (ERM trap set 1 builds the shared image "
          "cache, as their script implies); per set the test ROC-AUC "
          "(618 images, DISC's split) at the epoch with the highest validation ROC-AUC (154 images).", "",
          "| method | trap set 1 | 2 | 3 | 4 | 5 | mean ± SD | paper | Δ | within 0.05 | within 0.03 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("ERM", "DISC"):
        x = df[df.method == m].sort_values("trapset")
        md.append(f"| {m} | " + " | ".join(f"{a:.3f} (ep {e})" for a, e in zip(x.test_auroc, x.best_epoch)) +
                  f" | {res[m]['mean']:.3f} ± {res[m]['sd']:.3f} | {PAPER[m]:.3f} | {res[m]['diff']:+.3f} | {'yes' if res[m]['within'] else 'no'} | {'yes' if res[m]['within_0.03'] else 'no'} |")
    md += ["", f"**Gate (both 5-set means within 0.05): {'PASSED' if res['gate_passed'] else 'FAILED'}.** {res['reading']}."]
    open(f"{OUT}/faithfulness_gate.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
