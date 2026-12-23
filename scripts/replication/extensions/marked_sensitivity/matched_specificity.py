"""HIBA: sensitivity of the masked and whole-image classifiers at equal specificity (post hoc, *), saved scores only.

Unmodified images (no disc anywhere). In every fold the threshold is set on the test images themselves so that specificity is 85, 90 or 95 %;
this compares discrimination, it is not a deployable rule. Mean of five folds; 10,000 patient-group draws within folds, thresholds recomputed."""
import numpy as np, pandas as pd
P = "results/predictions/"; d = pd.concat([pd.read_csv(P + "A74_loc_confirm/HIBA.csv.gz"), pd.read_csv(P + "A83_final_checks/part1_hiba_whole_image.csv.gz")])
d = d[(d.test_condition == "unmodified") & d.model.isin(["A1-in", "A1-out", "B1-in", "B1-out", "T4"])]; w = d.pivot(index=["fold", "group", "image", "label"], columns="model", values="score").reset_index()
rng = np.random.default_rng(20261223); B = 10000; M = ["A1-in", "A1-out", "B1-in", "B1-out", "T4"]; L = (.85, .90, .95); pt = np.zeros((len(M), 3)); D = np.zeros((B, len(M), 3))
for f, q in w.groupby("fold"):
    u, g = np.unique(q.group, return_inverse=True); W = np.vstack([np.ones(len(u), int)[None], rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B)])[:, g]; y = q.label.to_numpy()
    for i, m in enumerate(M):
        o = np.argsort(-q[m].to_numpy(), kind="stable"); fp = np.cumsum(W[:, o] * (y[o] == 0), 1); tp = np.cumsum(W[:, o] * (y[o] == 1), 1); fp = fp / fp[:, -1:]; tp = tp / np.maximum(tp[:, -1:], 1)
        for j, s in enumerate(L): r = np.where(fp <= 1 - s + 1e-12, tp, 0).max(1); pt[i, j] += r[0] / 5; D[:, i, j] += r[1:] / 5
out = []
def add(n, e, x): out.extend(dict(label="*", quantity=n, specificity=s, estimate=e[j], lo95=np.quantile(x[:, j], .025), hi95=np.quantile(x[:, j], .975)) for j, s in enumerate(L))
for i, m in enumerate(M): add("sensitivity " + m, pt[i], D[:, i])
for a, b in (("A1-out", "A1-in"), ("B1-out", "B1-in")): i, j = M.index(a), M.index(b); add(f"difference {a} - {b}", pt[i] - pt[j], D[:, i] - D[:, j])
o = pd.DataFrame(out); o.to_csv("results/extensions/marked_sensitivity_20261223/matched_specificity.csv", index=False); print(o.round(3).to_string())
