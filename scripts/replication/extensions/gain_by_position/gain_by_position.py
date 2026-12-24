"""Descriptive, after the results: gain from masking (mask - whole image) for every training and test position of the disc, and the gain outside minus the gain inside, paired bootstrap by lesion or patient.
Uses committed predictions (A74, A83, A86). Run from the repository root:  python gain_by_position.py draws BCN|PAD|HAM|HIBA <seed> <n> ;  python gain_by_position.py table"""
import sys, json, glob, numpy as np, pandas as pd
P0 = "results/predictions/"; OUT = "results/extensions/gain_by_position"
def load(ds):
    if ds == "HIBA":
        a = pd.read_csv(P0 + "A74_loc_confirm/HIBA.csv.gz", low_memory=False); b = pd.read_csv(P0 + "A83_final_checks/part1_hiba_whole_image.csv.gz", low_memory=False); d = pd.concat([a, b], ignore_index=True).rename(columns={"fold": "split"})
    else: d = pd.read_csv(P0 + "A86_matched_whole/" + {"BCN": "bcn20000", "PAD": "pad_ufes_20", "HAM": "ham10000"}[ds] + ".csv.gz", low_memory=False)
    d = d[d.model.isin(["A1-in", "A1-out", "B1-in", "B1-out"]) & d.test_condition.isin(["disc inside", "disc outside"])].copy(); d["group"] = (d.split.astype(str) + "|" if ds == "BCN" else "") + d.group.astype(str); return d
def setup(ds):
    d = load(ds); K = sorted(d.split.unique()); G = {g: i for i, g in enumerate(sorted(d.group.unique()))}; P = {}
    for key, x in d.groupby(["model", "test_condition", "split"]):
        o = np.argsort(x.score.values, kind="stable"); s = x.score.values[o]; P[key] = x.label.values[o].astype(float), x.group.map(G).values[o], np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    st = [np.flatnonzero([g.split("|")[0] == str(k) for g in sorted(G)]) for k in K] if ds == "BCN" else [np.arange(len(G))]
    cells = [(a, t) for a in ("in", "out") for t in ("disc inside", "disc outside") if (f"A1-{a}", t, K[0]) in P and (f"B1-{a}", t, K[0]) in P]; return K, P, st, cells, len(G)
def auc(p, w): y, g, e = p; W = w[g]; a = np.add.reduceat(W * y, e); n = np.add.reduceat(W * (1 - y), e); return (a * (np.cumsum(n) - .5 * n)).sum() / (a.sum() * n.sum())
def gains(K, P, cells, w): return [float(np.mean([auc(P[f"A1-{a}", t, k], w) - auc(P[f"B1-{a}", t, k], w) for k in K])) for a, t in cells]
if sys.argv[1] == "draws":
    ds, seed, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); K, P, st, cells, N = setup(ds); rng = np.random.default_rng([20261224, seed]); D = []
    for _ in range(n):
        w = np.zeros(N)
        for ix in st: w[ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
        D.append(gains(K, P, cells, w))
    np.save(f"/tmp/gbp_{ds}_{seed}.npy", np.array(D)); print(ds, seed, len(D))
else:
    R = {}
    for ds in ("BCN", "PAD", "HAM", "HIBA"):
        K, P, st, cells, N = setup(ds); e = gains(K, P, cells, np.ones(N)); D = np.concatenate([np.load(f) for f in sorted(glob.glob(f"/tmp/gbp_{ds}_*.npy"))]); q = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
        r = {f"trained {a}, {t}": [e[i], *q(D[:, i])] for i, (a, t) in enumerate(cells)}; i, o = cells.index(("in", "disc inside")), cells.index(("out", "disc outside")); r["gain outside minus gain inside (same position in training and test)"] = [e[o] - e[i], *q(D[:, o] - D[:, i])]; r["draws"] = len(D); R[ds] = r; print(ds, json.dumps({k: [round(z, 3) for z in v] if isinstance(v, list) else v for k, v in r.items()}))
    json.dump(R, open(OUT + ".json", "w"), indent=1)
