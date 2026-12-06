"""Round 4 comparison (README): our fine-tuned ROI arm vs their fine-tuned PanDerm, test scored once per run.
Their split: paired image bootstrap (10,000). Lesion-disjoint re-splits 0-2: crossed re-split x image bootstrap (2,000).
CIs reported at 95 % and at 1 - 0.05/6 (Bonferroni over the 6 arms tried on PanDerm, conservative for Holm)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parents[3]; O = Path("/workspace/data/p26_panderm/ft"); R4 = ROOT / "results/replication/panderm/round4"
R4.mkdir(parents=True, exist_ok=True); K = 9; MET = ("wf1", "bacc", "auroc", "aupr"); NARMS = 6
def metrics(y, P):
    Yh = np.eye(K)[y]; pr = P.argmax(1); ps = Yh.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Yh[:, ps], P[:, ps], average="weighted"), "aupr": average_precision_score(Yh[:, ps], P[:, ps], average="weighted")}
def load(run):
    d = pd.read_csv(O / run / "test.csv").sort_values("filename"); d.to_csv(R4 / f"{run}_test.csv", index=False)
    return d.filename.to_numpy(), d.true_label.to_numpy(), d.filter(like="probability_class_").to_numpy()
def pair(tag):
    fo, yo, Po = load(f"{tag}_roi"); ft, yt, Pt = load(f"{tag}_theirs"); assert (fo == ft).all() and (yo == yt).all(); return yo, Po, Pt
def summarise(setting, mo, mt, D):
    a = 0.05 / NARMS; rows = []
    for j, m in enumerate(MET):
        d = D[:, j]; rows.append({"setting": setting, "metric": m, "ours": mo[m], "theirs": mt[m], "diff": mo[m] - mt[m],
            "lo95": np.percentile(d, 2.5), "hi95": np.percentile(d, 97.5), "lo_adj": np.percentile(d, 100 * a / 2), "hi_adj": np.percentile(d, 100 * (1 - a / 2))})
    return rows
rng = np.random.default_rng(20261206); rows = []
y, Po, Pt = pair("their"); mo, mt = metrics(y, Po), metrics(y, Pt); D = []
for _ in range(10000):
    b = rng.integers(0, len(y), len(y)); a, t = metrics(y[b], Po[b]), metrics(y[b], Pt[b]); D.append([a[m] - t[m] for m in MET])
rows += summarise("their_split", mo, mt, np.array(D))
S = [pair(f"rs{k}") for k in (0, 1, 2)]
mo = {m: np.mean([metrics(y, Po)[m] for y, Po, _ in S]) for m in MET}; mt = {m: np.mean([metrics(y, Pt)[m] for y, _, Pt in S]) for m in MET}; D = []
for _ in range(2000):
    dd = []
    for kk in rng.integers(0, 3, 3):
        y, Po, Pt = S[kk]; b = rng.integers(0, len(y), len(y)); a, t = metrics(y[b], Po[b]), metrics(y[b], Pt[b]); dd.append([a[m] - t[m] for m in MET])
    D.append(np.mean(dd, 0))
rows += summarise("lesion_disjoint_rs012", mo, mt, np.array(D))
R = pd.DataFrame(rows); R.to_csv(R4 / "comparison_ft.csv", index=False); print(R.round(4).to_string())
beat = {s: bool(all(R[(R.setting == s) & (R.metric == m)].lo_adj.iloc[0] > 0 for m in ("wf1", "bacc", "auroc"))
                and not any(R[(R.setting == s)].hi_adj < 0)) for s in R.setting.unique()}
print("BEATEN:", beat); json.dump(beat, open(R4 / "verdict.json", "w"))
