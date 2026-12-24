"""Descriptive, after the results: gains over the plain classifier (N0) with the A87 settings, from the committed predictions. Run from the repository root:  python gains.py 2018|2019"""
import sys, json, numpy as np, pandas as pd
b = sys.argv[1]; d = pd.read_csv(f"results/predictions/A87_retune_isic/isic{b}_traps.csv.gz", low_memory=False)
M = ["N0", "N1", "RW-all"] + (["T4", "T5"] if b == "2018" else []); d = d[d.model.isin(M)]; u = "image" if b == "2018" else "group"
G = {g: i for i, g in enumerate(sorted(d[u].astype(str).unique()))}; K = sorted(d.split.unique()); P = {}
for (m, k), x in d.groupby(["model", "split"]):
    o = np.argsort(x.score.values, kind="stable"); s = x.score.values[o]; P[m, k] = x.label.values[o].astype(float), x[u].astype(str).map(G).values[o], np.r_[0, np.flatnonzero(np.diff(s)) + 1]
def auc(p, w): y, g, e = p; W = w[g]; a = np.add.reduceat(W * y, e); n = np.add.reduceat(W * (1 - y), e); return (a * (np.cumsum(n) - .5 * n)).sum() / (a.sum() * n.sum())
A = lambda w: {m: np.mean([auc(P[m, k], w) for k in K]) for m in M}
C = [("N1", "N0"), ("RW-all", "N0"), ("RW-all", "N1")] + ([("T5", "T4"), ("T5", "RW-all")] if b == "2018" else []); rng = np.random.default_rng(20261224); p0 = A(np.ones(len(G))); D = []
for _ in range(3000): z = A(np.bincount(rng.integers(0, len(G), len(G)), minlength=len(G)).astype(float)); D.append([z[x] - z[y] for x, y in C])
r = {f"{x} - {y}": [float(p0[x] - p0[y]), *map(float, np.percentile(np.array(D)[:, i], [2.5, 97.5]))] for i, (x, y) in enumerate(C)}; print({k: [round(q, 4) for q in v] for k, v in r.items()}); json.dump(r, open(f"results/extensions/retune_isic_20261224/gains_{b}.json", "w"), indent=1)
