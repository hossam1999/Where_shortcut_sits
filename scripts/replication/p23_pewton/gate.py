"""Pre-registered gate (README): paper Table 5 accuracy and AUC on the full DCA test set must lie inside our 5-seed 95% interval
(mean +- t(0.975,4) SD) for the clean and the realistic-DCA model. Writes results/replication/pewton/gate.{json,md}."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
RES = Path(__file__).resolve().parents[3] / "results/replication/pewton"
PAPER = {"clean": {"acc": 0.57, "auc": 0.61}, "realistic": {"acc": 0.61, "auc": 0.66}}
T6 = {"clean": {"large": {"acc": 0.51, "auc": 0.58}}, "realistic": {"large": {"acc": 0.60, "auc": 0.63}}}
import pandas as pd
from sklearn.metrics import roc_auc_score
def micro_auc(df):   # their README reports "Micro-Average" metrics: AUC over the flattened one-hot (mel, oth) outputs
    y = (df.y == 0).astype(int).to_numpy(); p = df.p_mel.to_numpy()
    return roc_auc_score(np.c_[y, 1 - y].ravel(), np.c_[p, 1 - p].ravel())
VARIANT = __import__("sys").argv[1:] == ["micro"]
t = stats.t.ppf(0.975, 4); out = {"auc_definition": "micro (variant)" if VARIANT else "standard binary"}; lines = ["| model | metric | paper | ours mean ± SD (5 seeds) | 95% interval | inside |", "|---|---|---|---|---|---|"]
for k, P in PAPER.items():
    R = [json.load(open(RES / f"{k}_seed{s}.json")) for s in range(5)]
    for m, pv in P.items():
        v = np.array([micro_auc(pd.read_csv(RES / f"{k}_seed{s}_test.csv.gz")) for s in range(5)]) if (VARIANT and m == "auc") \
            else np.array([r["tests"]["all"][m] for r in R]); mu, sd = v.mean(), v.std(ddof=1); lo, hi = mu - t * sd, mu + t * sd
        ok = bool(lo <= pv <= hi); out[f"{k}_{m}"] = {"paper": pv, "mean": mu, "sd": sd, "lo": lo, "hi": hi, "inside": ok, "seeds": v.tolist()}
        lines.append(f"| {k} | {m} | {pv:.2f} | {mu:.3f} ± {sd:.3f} | [{lo:.3f}, {hi:.3f}] | {'yes' if ok else 'NO'} |")
    for size, P6 in T6[k].items():
        for m, pv in P6.items():
            v = np.array([r["tests"][size][m] for r in R]); out[f"{k}_{size}_{m}"] = {"paper": pv, "mean": v.mean(), "sd": v.std(ddof=1)}
out["REPRODUCED"] = all(v["inside"] for kk, v in out.items() if isinstance(v, dict) and "inside" in v)
suf = "_variant_micro_auc" if VARIANT else ""
json.dump(out, open(RES / f"gate{suf}.json", "w"), indent=1)
open(RES / f"gate{suf}.md", "w").write("\n".join(lines) + f"\n\nREPRODUCED = {out['REPRODUCED']}\n")
print("\n".join(lines)); print("REPRODUCED", out["REPRODUCED"])
for kk in ("clean_large_acc", "clean_large_auc", "realistic_large_acc", "realistic_large_auc"):
    print(kk, round(out[kk]["paper"], 2), round(out[kk]["mean"], 3), "+-", round(out[kk]["sd"], 3))
