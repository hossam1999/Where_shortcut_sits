"""Round-2 evaluation (README): a2, a3 vs their probe on their split (paired image bootstrap, 10,000) and on the 5 lesion-disjoint
re-splits (crossed re-split x image bootstrap, 2,000); Holm over ALL thesis arms on this paper (a, b from round 1; a2, a3)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parents[3]; RES = ROOT / "results/replication/panderm"; K = 9; MET = ("wf1", "bacc", "auroc", "aupr")
def metrics(y, P):
    Y = np.eye(K)[y]; pr = P.argmax(1); ps = Y.sum(0) > 0
    return {"wf1": f1_score(y, pr, average="weighted"), "bacc": balanced_accuracy_score(y, pr),
            "auroc": roc_auc_score(Y[:, ps], P[:, ps], average="weighted"), "aupr": average_precision_score(Y[:, ps], P[:, ps], average="weighted")}
def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r) * p[i])); adj[i] = run
    return adj
rng = np.random.default_rng(20261206); rows = []
# their split
te = pd.read_csv(RES / "test_index.csv"); y = te.label.to_numpy()
th = pd.read_csv(RES / "lp/bcn20000.csv").set_index("filename").loc[te.image]; Pt = th[[f"probability_class_{k}" for k in range(K)]].to_numpy()
boots = [rng.integers(0, len(y), len(y)) for _ in range(10000)]
for a in ("a2", "a3"):
    Po = np.load(RES / f"round2/probs_{a}_theirsplit.npy"); mo, mt = metrics(y, Po), metrics(y, Pt)
    D = np.array([[metrics(y[b], Po[b])[k] - metrics(y[b], Pt[b])[k] for k in MET] for b in boots])
    for j, k in enumerate(MET):
        d = D[:, j]; rows.append({"setting": "their_split", "arm": a, "metric": k, "ours": mo[k], "theirs": mt[k], "diff": mo[k] - mt[k],
                                  "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
r1 = pd.read_csv(RES / "comparison.csv"); r1 = r1[r1.metric.isin(MET) & r1.arm.isin(["a_panderm_masked_cmc", "b_dino518_masked_cmc"])].assign(setting="their_split")
# lesion-disjoint
out = np.load(RES / "lesion_split/resplits.npy", allow_pickle=True).item()
for a in ("a2", "a3"):
    P = {k: np.load(RES / f"round2/probs_{a}_resplit{k}.npy") for k in range(5)}
    pts = {m: np.mean([metrics(out[k]["y"], P[k])[m] - metrics(out[k]["y"], out[k]["P"]["theirs"])[m] for k in range(5)]) for m in MET}
    D = []
    for _ in range(2000):
        dd = []
        for kk in rng.integers(0, 5, 5):
            o = out[kk]; b = rng.integers(0, len(o["y"]), len(o["y"])); mo, mt = metrics(o["y"][b], P[kk][b]), metrics(o["y"][b], o["P"]["theirs"][b])
            dd.append([mo[m] - mt[m] for m in MET])
        D.append(np.mean(dd, 0))
    D = np.array(D)
    for j, m in enumerate(MET):
        d = D[:, j]; rows.append({"setting": "lesion_disjoint", "arm": a, "metric": m, "ours": np.mean([metrics(out[k]["y"], P[k])[m] for k in range(5)]),
                                  "theirs": np.mean([metrics(out[k]["y"], out[k]["P"]["theirs"])[m] for k in range(5)]), "diff": pts[m],
                                  "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
R = pd.DataFrame(rows)
l1 = RES / "lesion_split/comparison_lesion_split.csv"
prev = [r1[["setting", "arm", "metric", "p"]]]
if l1.exists():
    x = pd.read_csv(l1); prev.append(x[x.metric.isin(MET) & x.arm.isin(["a_panderm_masked_cmc", "b_dino518_masked_cmc"])].assign(setting="lesion_disjoint")[["setting", "arm", "metric", "p"]])
ALL = pd.concat(prev + [R[["setting", "arm", "metric", "p"]]])
for (s, m), g in ALL.groupby(["setting", "metric"]):
    adj = dict(zip(g.arm, holm(g.p.to_numpy())))
    R.loc[(R.setting == s) & (R.metric == m), "p_holm_all_arms"] = R.loc[(R.setting == s) & (R.metric == m), "arm"].map(adj)
R.to_csv(RES / "round2/comparison_round2.csv", index=False); pd.set_option("display.width", 200); print(R.round(4).to_string())
