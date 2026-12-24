"""Descriptive, after the results: HIBA at 90/10, five disc assignments; intervals that cross assignments with patients. From committed predictions (A83 part 2, A88 part 1). Run from the repository root."""
import json, re, numpy as np, pandas as pd
P0 = "results/predictions/"; a = pd.read_csv(P0 + "A83_final_checks/part2_hiba_links.csv.gz", low_memory=False); b = pd.read_csv(P0 + "A88_last_checks/part1_hiba_links_whole_image.csv.gz", low_memory=False)
def tag(d): t = d.train_condition.astype(str); d["link"] = t.str.extract(r"link (\d+)")[0].astype(float); d["seed"] = t.str.extract(r"assignment (\d+)")[0].astype(float); return d
a, b = tag(a), tag(b); print(a[["model", "link", "seed", "test_condition"]].drop_duplicates().head(8).to_string()); d = pd.concat([a, b]); d = d[(d.link == 90) & d.test_condition.isin(["disc inside", "disc outside"])]
G = {g: i for i, g in enumerate(sorted(d.group.astype(str).unique()))}; S = sorted(d.seed.unique()); P = {}
for k, x in d.groupby(["model", "test_condition", "seed", "fold"]): o = np.argsort(x.score.values, kind="stable"); s = x.score.values[o]; P[k] = x.label.values[o].astype(float), x.group.astype(str).map(G).values[o], np.r_[0, np.flatnonzero(np.diff(s)) + 1]
def auc(p, w): y, g, e = p; W = w[g]; u = np.add.reduceat(W * y, e); n = np.add.reduceat(W * (1 - y), e); return (u * (np.cumsum(n) - .5 * n)).sum() / (u.sum() * n.sum())
def q(w, s):
    f = lambda m, t: np.mean([auc(P[m, t, s, k], w) for k in range(5)]); I, O = "disc inside", "disc outside"
    gi, go = f("A1-in", I) - f("B1-in", I), f("A1-out", O) - f("B1-out", O); return [f("A1-in", O) - f("A1-in", I) - (f("A1-out", O) - f("A1-out", I)), go, gi, go - gi]
one = np.ones(len(G)); E = np.array([q(one, s) for s in S]); rng = np.random.default_rng(20261224); D = []
for _ in range(2000): w = np.bincount(rng.integers(0, len(G), len(G)), minlength=len(G)).astype(float); D.append(np.mean([q(w, s) for s in rng.choice(S, len(S))], 0))
D = np.array(D); R = {n: [float(E[:, i].mean()), *map(float, np.percentile(D[:, i], [2.5, 97.5]))] for i, n in enumerate(("interaction of the mask", "gain outside", "gain inside", "gain outside minus gain inside"))}
print({k: [round(z, 3) for z in v] for k, v in R.items()}); json.dump(R, open("results/extensions/assignments_crossed.json", "w"), indent=1)
