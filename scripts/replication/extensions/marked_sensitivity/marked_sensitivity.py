"""HIBA (A74): sensitivity for melanomas and specificity for other lesions, separately for images with and without the disc.

Post hoc (*), saved predictions only, no fit. An image is marked if a score of any saved classifier differs between
the disc and the unmodified version; DermLIP (A81) receives the whole photograph, so this finds all 971 marked images (20 melanomas).
Thresholds: the committed validation thresholds of A80 (balanced accuracy, one per fold).
Intervals: 10,000 patient-group bootstrap draws, groups resampled within folds, pooled over folds."""
import numpy as np, pandas as pd
R = "results/"; d = pd.read_csv(R + "predictions/A74_loc_confirm/HIBA.csv.gz"); t = pd.read_csv(R + "extensions/final_outputs_20261223/binary/thresholds.csv")
t = t[t.set == "A74_HIBA"]; T = {(m, int(p)): v for m, p, v in zip(t.model, t.part, t.threshold)}
w = d.pivot_table(index=["image", "fold", "label", "group"], columns=["model", "test_condition"], values="score").reset_index(level=["fold", "label", "group"])
fold, y, g = (w[c].to_numpy().astype(int) for c in ("fold", "label", "group"))
mk = pd.Series(False, index=w.index)
for p in ("A74_loc_confirm/HIBA", "A81_encoder_location/HIBA/DL"):
    e = pd.read_csv(R + f"predictions/{p}.csv.gz"); e = e[e.test_condition.isin(["unmodified", "disc inside", "disc outside"])]
    for m, q in e.groupby("model"):
        v = q.pivot(index="image", columns="test_condition", values="score").loc[w.index]
        for c in ("disc inside", "disc outside"): mk |= (v[c] - v["unmodified"]).abs() > 1e-7
mk = mk.to_numpy(); assert mk.sum() == 971 and (mk & (y == 1)).sum() == 20
assert np.allclose(w[("A1-in", "disc inside")][~mk], w[("A1-in", "unmodified")][~mk], atol=1e-5)
print("images", len(w), "marked", mk.sum(), "marked melanomas", (mk & (y == 1)).sum(), "marked others", (mk & (y == 0)).sum())
rng = np.random.default_rng(20261223); key = fold * 100000 + g; u, gi = np.unique(key, return_inverse=True); uf = u // 100000
W = np.zeros((10000, len(u)), np.int32)
for f in range(5):
    j = np.where(uf == f)[0]; W[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=10000)
out = []
for m in ("A1-in", "A1-out", "T4"):
    for c in ("disc outside", "disc inside", "unmodified"):
        s = w[(m, c)].to_numpy()
        for rule in ("validation", "0.5"):
            hit = s >= (np.array([T[(m, f)] for f in fold]) if rule == "validation" else .5)
            for lab, name in ((1, "sensitivity"), (0, "specificity")):
                for q, n in ((mk, "with the disc"), (~mk, "without the disc")):
                    r = np.where((y == lab) & q)[0]; ok = hit[r] if lab else ~hit[r]
                    num = np.bincount(gi[r], ok, len(u)); den = np.bincount(gi[r], minlength=len(u)); D = W @ den; B = (W @ num)[D > 0] / D[D > 0]
                    out.append(dict(label="*", model=m, test_condition=c, threshold=rule, measure=name, images=n, n=len(r), estimate=ok.mean(), lo95=np.quantile(B, .025), hi95=np.quantile(B, .975), n_valid=len(B)))
o = pd.DataFrame(out); o.to_csv(R + "extensions/marked_sensitivity_20261223/results.csv", index=False); print(o[o.threshold == "validation"].round(3).to_string())
