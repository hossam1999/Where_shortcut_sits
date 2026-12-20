"""Descriptive analysis of the unchanged pilot rule: identical folds and coefficients (pilot.py functions), per-class recall,
fixed / broken decisions, melanoma / SCC recall, per-fold consistency, and an exploratory lesion-group bootstrap of validation
differences (decisions held fixed; the rule is not re-estimated inside draws)."""
import sys, json, warnings, numpy as np
sys.path.insert(0, "/workspace/data/extensions/t4_9_decision_pilot_work"); import pilot as p
from sklearn.model_selection import StratifiedGroupKFold
V = "/workspace/data/extensions/t4_9_decision_pilot_work/val"; K = 9; B = 10000
def decisions(d):
    idx = np.argsort(d["image"]); y, g = d["y"][idx], d["lesion"][idx]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        parts = list(StratifiedGroupKFold(3, shuffle=True, random_state=p.SEED).split(y, y, g))
    out = {}
    for a in p.ARMS:
        P = p.probabilities(d[a][idx], len(y)); new = np.full(len(y), -1); coef = []
        for tr, te in parts:
            s, o = p.coefficients(y[tr], P[tr]); new[te] = (P[te] * s + o).argmax(1); coef.append({"a": s.tolist(), "b": o.tolist()})
        out[a + "_base"] = P.argmax(1); out[a + "_rule"] = new; out[a + "_coef"] = coef
    return y, g, out
def cm_stats(C):   # C: (..., K, K) weighted confusion
    n = C.sum(-1); m = C.sum(-2); tp = np.diagonal(C, axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(n + m, 1e-300); rec = tp / np.maximum(n, 1e-300)
    return (f1 * n).sum(-1) / n.sum(-1), rec.mean(-1), rec
rng = np.random.default_rng(20261220); res = {"splits": {}}; boot = {}
names = None
for k in range(5):
    sp = f"rs{k}"; d = dict(np.load(f"{V}/{sp}_validation.npz")); names = d["class_names"].tolist()
    y, g, D = decisions(d); n = len(y); ug, gi = np.unique(g, return_inverse=True)
    W = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=B)[:, gi].astype(float)   # lesion-group bootstrap weights
    S = {}
    for key in ("t4_base", "t4_rule", "r0_base", "r0_rule", "r7_base", "r7_rule"):
        oh = np.zeros((n, K * K)); oh[np.arange(n), K * y + D[key]] = 1
        wf, ba, rec = cm_stats((oh.sum(0)).reshape(K, K)); bw, bb, _ = cm_stats((W @ oh).reshape(B, K, K))
        S[key] = {"wf1": float(wf), "bacc": float(ba), "recall": rec.tolist()}; boot.setdefault(key, []).append(np.stack([bw, bb], 1))
    fx = {a: {"changed": int((D[a + "_base"] != D[a + "_rule"]).sum()), "fixed": int(((D[a + "_rule"] == y) & (D[a + "_base"] != y)).sum()),
              "broken": int(((D[a + "_rule"] != y) & (D[a + "_base"] == y)).sum())} for a in p.ARMS}
    res["splits"][sp] = {"metrics": S, "decisions": fx, "class_counts": np.bincount(y, minlength=K).tolist(), "groups": int(len(ug)),
                         "t4_coefficients": D["t4_coef"]}
res["class_names"] = names
bm = {k: np.mean(v, 0) for k, v in boot.items()}    # (B, 2): mean over the five splits per draw
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
pt = {k: [float(np.mean([res["splits"][f"rs{i}"]["metrics"][k][m] for i in range(5)])) for m in ("wf1", "bacc")] for k in bm}
res["mean"] = pt; res["exploratory_bootstrap_95"] = {}
for a, b in (("t4_rule", "t4_base"), ("t4_rule", "r0_base"), ("t4_rule", "r0_rule"), ("t4_rule", "r7_rule"), ("t4_rule", "r7_base"), ("r0_rule", "r0_base"), ("r7_rule", "r7_base")):
    dd = bm[a] - bm[b]
    res["exploratory_bootstrap_95"][f"{a} - {b}"] = {"wf1": [pt[a][0] - pt[b][0]] + ci(dd[:, 0]), "bacc": [pt[a][1] - pt[b][1]] + ci(dd[:, 1])}
json.dump(res, open("/workspace/data/extensions/t4_9_decision_pilot_work/analysis.json", "w"), indent=1)
print(json.dumps({"mean": pt, "boot": res["exploratory_bootstrap_95"]}, indent=1))
for k in range(5):
    s = res["splits"][f"rs{k}"]; m = s["metrics"]
    print(f"rs{k}", {a: (round(m[a]["wf1"], 4), round(m[a]["bacc"], 4)) for a in m}, s["decisions"])
for a in ("t4_base", "t4_rule", "r0_base", "r0_rule", "r7_base", "r7_rule"):
    print(a, "recall", [round(np.mean([res["splits"][f"rs{i}"]["metrics"][a]["recall"][c] for i in range(5)]), 3) for c in range(K)])
