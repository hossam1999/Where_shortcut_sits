"""Round 5 frozen recipe (round5/frozen_arm.json) scored ONCE on PanDerm's test: their split (paired image bootstrap 10,000) and
the 5 lesion-disjoint re-splits (crossed re-split x image bootstrap 2,000), vs their probe — same comparison as round 3.
CIs at 95 % and at 1 - 0.05/7 (Bonferroni over the 7 arms tried on PanDerm; conservative for Holm)."""
import json
import numpy as np, pandas as pd
import r5lib as L
fz = json.load(open(L.R5 / "frozen_arm.json")); X = L.feats(fz["pool"], fz["tta"]); MET = ("wf1", "bacc", "auroc", "aupr"); A = 0.05 / 7
rng = np.random.default_rng(20261206); rows = []; M = L.metrics
def row(setting, mo, mt, D):
    for j, m in enumerate(MET):
        d = D[:, j]; rows.append({"setting": setting, "metric": m, "ours": mo[m], "theirs": mt[m], "diff": mo[m] - mt[m],
            "lo95": np.percentile(d, 2.5), "hi95": np.percentile(d, 97.5), "lo_adj": np.percentile(d, 100 * A / 2), "hi_adj": np.percentile(d, 100 * (1 - A / 2)),
            "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})
idx = L.split_idx("their"); v, ch, Po, _ = L.fit_arm(idx, fz["pool"], fz["tta"], fz["head"], X); np.save(L.R5 / "probs_r5_their.npy", Po); print("their", ch, flush=True)
te = pd.read_csv(L.RES / "test_index.csv"); assert (te.label.to_numpy() == L.Y[idx["test"]]).all()
Pt = pd.read_csv(L.RES / "lp/bcn20000.csv").set_index("filename").loc[te.image][[f"probability_class_{k}" for k in range(9)]].to_numpy(); y = te.label.to_numpy()
D = []
for _ in range(10000):
    b = rng.integers(0, len(y), len(y)); a, t = M(y[b], Po[b]), M(y[b], Pt[b]); D.append([a[m] - t[m] for m in MET])
row("their_split", M(y, Po), M(y, Pt), np.array(D))
out = np.load(L.RES / "lesion_split/resplits.npy", allow_pickle=True).item(); P2 = {}
for k in range(5):
    idx = L.split_idx(f"rs{k}"); assert (np.asarray(out[k]["idx_test"]) == idx["test"]).all()
    v, ch, P2[k], _ = L.fit_arm(idx, fz["pool"], fz["tta"], fz["head"], X); np.save(L.R5 / f"probs_r5_rs{k}.npy", P2[k]); print("rs", k, ch, flush=True)
D = []
for _ in range(2000):
    dd = []
    for kk in rng.integers(0, 5, 5):
        o = out[kk]; b = rng.integers(0, len(o["y"]), len(o["y"])); a, t = M(o["y"][b], P2[kk][b]), M(o["y"][b], o["P"]["theirs"][b]); dd.append([a[m] - t[m] for m in MET])
    D.append(np.mean(dd, 0))
mo = {m: np.mean([M(out[k]["y"], P2[k])[m] for k in range(5)]) for m in MET}; mt = {m: np.mean([M(out[k]["y"], out[k]["P"]["theirs"])[m] for k in range(5)]) for m in MET}
row("lesion_disjoint", mo, mt, np.array(D))
R = pd.DataFrame(rows); R.to_csv(L.R5 / "comparison_r5.csv", index=False); print(R.round(4).to_string())
beat = {s: bool(all(R[(R.setting == s) & (R.metric == m)].lo_adj.iloc[0] > 0 for m in ("wf1", "bacc", "auroc")) and not (R[R.setting == s].hi_adj < 0).any())
        for s in R.setting.unique()}
print("BEATEN (adjusted rule):", beat, flush=True); json.dump(beat, open(L.R5 / "verdict.json", "w"))
