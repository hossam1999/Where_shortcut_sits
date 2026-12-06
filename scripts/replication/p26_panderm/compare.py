"""Paired image bootstrap: our arms vs PanDerm's reproduced linear probe on their BCN20000 test (README rules). Metrics as the
paper: weighted F1, balanced accuracy, AUROC (OvR, class-frequency weighted), AUPR (weighted). Holm over arms a and b.
Also the thesis view: test images with vignetting touching the lesion vs the rest (descriptive)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / "results/replication/panderm"; K = 9
te = pd.read_csv(RES / "test_index.csv"); th = pd.read_csv(RES / "lp/bcn20000.csv").set_index("filename").loc[te.image]
Pt = th[[f"probability_class_{k}" for k in range(K)]].to_numpy(); y = te.label.to_numpy()
assert (th.true_label.to_numpy() == y).all()
fl = pd.read_csv(ROOT / "results/replication/isic2019_artifacts/isic2019_artifact_flags.csv").set_index("image")
vin = fl.reindex(te.isic_id).mvig_in_roi.fillna(False).astype(bool).to_numpy()

def metrics(y, P):
    Y = np.eye(K)[y]; pr = P.argmax(1); present = Y.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Y[:, present], P[:, present], average="weighted"),
            "aupr": average_precision_score(Y[:, present], P[:, present], average="weighted")}
def holm(p):
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj
rng = np.random.default_rng(20261205); B = 10000; n = len(y); boots = [rng.integers(0, n, n) for _ in range(B)]
arms = [a for a in ("a_panderm_masked_cmc", "b_dino518_masked_cmc", "panderm_masked", "erm_panderm_ourhead") if (RES / f"probs_{a}.npy").exists()]
rows = []
for a in arms:
    Po = np.load(RES / f"probs_{a}.npy"); mo, mt = metrics(y, Po), metrics(y, Pt)
    D = np.array([[metrics(y[b], Po[b])[k] - metrics(y[b], Pt[b])[k] for k in mo] for b in boots])
    for j, k in enumerate(mo):
        d = D[:, j]; p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append({"arm": a, "metric": k, "ours": mo[k], "theirs": mt[k], "diff": mo[k] - mt[k], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": p})
    for sub, m in (("vig_in_roi", vin), ("rest", ~vin)):
        so, st = metrics(y[m], Po[m]), metrics(y[m], Pt[m])
        rows.append({"arm": a, "metric": f"subgroup_{sub}_bacc", "ours": so["bacc"], "theirs": st["bacc"], "diff": so["bacc"] - st["bacc"], "n": int(m.sum())})
        rows.append({"arm": a, "metric": f"subgroup_{sub}_acc", "ours": float((Po[m].argmax(1) == y[m]).mean()), "theirs": float((Pt[m].argmax(1) == y[m]).mean()),
                     "diff": float((Po[m].argmax(1) == y[m]).mean() - (Pt[m].argmax(1) == y[m]).mean()), "n": int(m.sum())})
R = pd.DataFrame(rows)
for k in ("wf1", "bacc", "auroc", "aupr"):
    m = (R.metric == k) & R.arm.isin(["a_panderm_masked_cmc", "b_dino518_masked_cmc"])
    R.loc[m, "p_holm"] = holm(R.loc[m, "p"].to_numpy())
R.to_csv(RES / "comparison.csv", index=False); pd.set_option("display.width", 220)
print(R.round(4).to_string())
