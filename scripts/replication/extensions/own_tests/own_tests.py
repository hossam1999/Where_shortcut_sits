"""Descriptive, after the results: the reweighted method (T5) and the full method (T4) on the test that each compared paper used, from saved scores.
Paired bootstrap (images; lesion groups for ISIC 2019).  Run from the repository root:  python own_tests.py epvt|disc|cpt   (one JSON file each)"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = "results/"; O = "results/extensions/own_tests_{}.json"; r = np.random.default_rng(20261224); w = sys.argv[1]; B = {"epvt": 2000}.get(w, 10000)


def auc(y, s): k = rankdata(s); p = y.sum(); return (k[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def run(frames, cols, note):
    U = np.unique(np.concatenate([f.u.values for f in frames])); ix = [np.searchsorted(U, f.u.values) for f in frames]; k = list(cols)
    A = [(f.label.values, {c: f[c].values for cs in cols.values() for c in cs}) for f in frames]
    st = lambda a, i: np.array([np.mean([auc(a[0][i], a[1][c][i]) for c in cs]) for cs in cols.values()])
    p = np.mean([st(a, np.arange(len(a[0]))) for a in A], 0); D = []
    for _ in range(B): q = np.bincount(r.integers(0, len(U), len(U)), minlength=len(U)); D.append(np.mean([st(a, np.repeat(np.arange(len(j)), q[j])) for a, j in zip(A, ix)], 0))
    D = np.array(D); o = {"note": note, "images_per_split": [len(f) for f in frames], "draws": B, "auroc": dict(zip(k, p.tolist())), "difference_to_" + k[-1]: {m: [float(p[i] - p[-1]), *np.percentile(D[:, i] - D[:, -1], [2.5, 97.5]).tolist()] for i, m in enumerate(k[:-1])}}
    json.dump(o, open(O.format(w), "w"), indent=1); print(json.dumps(o))


a = pd.read_csv(R + "predictions/A84_combined_method/part1_isic2018_traps.csv.gz"); T5 = lambda x, k: x[(x.split == k) & (x.model == "T5")]
if w == "epvt":
    f = T5(pd.read_csv(R + "predictions/A84_combined_method/part2_isic2019_traps.csv.gz"), 1)[["image", "label", "group", "score"]].rename(columns={"score": "T5", "group": "u"})
    e = pd.read_csv(R + "replication/epvt/arms/scores_test_bias1.csv.gz"); e = e[e.method == "EPVT"]; y = e[e.seed == 0].set_index("image").label
    f = f.merge(e.pivot(index="image", columns="seed", values="score").add_prefix("E"), left_on="image", right_index=True, validate="1:1"); assert len(f) == 6181 and (y.loc[f.image].values == f.label.values).all()
    run([f], {"T5": ["T5"], "EPVT": [f"E{i}" for i in range(5)]}, "ISIC 2019 trap sets, bias 1, split 1; EPVT: mean AUROC of five runs of the authors' code")
if w == "disc":
    d = pd.read_csv(R + "replication/disc/arms/scores_test.csv.gz"); d = d[(d.rule == "their") & (d.method == "DISC")]; F = []
    for k in range(1, 6):
        f = T5(a, k).merge(d[d.trapset == k][["image_id", "label", "score"]].rename(columns={"score": "DISC", "label": "l2"}), left_on="image", right_on="image_id", validate="1:1"); assert (f.l2 == f.label).all(); F.append(f.rename(columns={"score": "T5"}).assign(u=f.image))
    run(F, {"T5": ["T5"], "DISC": ["DISC"]}, "ISIC 2018 trap sets, images that are test images in both pipelines; DISC: one run of the released code, below the published value")
if w == "cpt":
    c = pd.read_csv(R + "predictions/A75_cpt/isic2018_traps.csv.gz"); c = c[c.split == 5]; p = c[(c.model == "CPT variant P") & (c.test_condition == "best")].pivot(index="image", columns="train_condition", values="score")
    f = T5(a, 5)[["image", "label", "score"]].rename(columns={"score": "T5"}).assign(u=lambda z: z.image).merge(p, left_on="image", right_index=True, validate="1:1"); f["T4"] = f.image.map(c[c.model == "T4"].set_index("image").score); assert len(f) == 618
    run([f], {"T5": ["T5"], "T4": ["T4"], "CPT": list(p.columns)}, "ISIC 2018 trap set 5, the split of the CPT paper; CPT: mean AUROC of three runs of our implementation")
