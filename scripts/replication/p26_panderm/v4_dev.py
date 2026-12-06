"""Round 6 development (README): v4 candidates = view {plain||masked, masked} x eraser {mask_cmc (v3), within-class LEACE}, all with
the v3 features (last-4 CLS+mean, D4) and head. Scored on (1) PanDerm validation: margin over their probe on W-F1, BACC, AUROC on
their split's val and re-split 4's val (never test sets); (2) the dev location benchmark (v4_devloc.py; reversed-presence dev
test AUROC, disc outside / inside). Rule: eligible = worst PanDerm validation margin > 0; among eligible, maximise the mean dev
location AUROC (outside, inside). No paper's test image is scored here. Writes round6/dev.csv, round6/frozen_v4.json."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2] / "scripts/replication/arm_v3")]
import r5lib as L, armv4
R6 = L.RES / "round6"; R6.mkdir(exist_ok=True); OUT = L.W / "v4dev"
ref = json.load(open(L.R5 / "frozen_arm.json"))["their_probe_val"]; X = L.feats("clsmean4", "d4")
d = pd.read_csv(OUT / "devloc.csv"); Fc = np.load(OUT / "clean.npy").astype(np.float32); pi = np.load(OUT / "present_idx.npy")
Fd = {v: np.load(OUT / f"disc_{v}.npy").astype(np.float32) for v in ("outside", "inside")}; rows = []
for view, er in itertools.product(("plain_masked", "masked"), ("cmc", "leace")):
    r = {"view": view, "eraser": er}
    for sp in ("their", "rs4"):
        idx = L.split_idx(sp); y = {s: L.Y[i] for s, i in idx.items() if s != "test"}
        P, ch = armv4.fit({s: X[idx[s]] for s in ("train", "val")}, y, L.A_all[idx["train"]], view, er); m = L.metrics(y["val"], P["val"])
        for k in ("wf1", "bacc", "auroc"): r[f"{sp}_margin_{k}"] = m[k] - ref[sp][k]
    for v in ("outside", "inside"):
        F = Fc.copy(); F[pi] = Fd[v]; idx = {s: np.flatnonzero((d.dev == s).to_numpy()) for s in ("train", "val", "test")}
        y = {s: d.binary_label.to_numpy()[i] for s, i in idx.items()}
        P, ch = armv4.fit({s: F[i] for s, i in idx.items()}, y, d.present.to_numpy()[idx["train"]].astype(int)[:, None], view, er)
        r[f"devloc_{v}"] = roc_auc_score(y["test"], P["test"][:, 1]); r[f"devloc_{v}_choice"] = str({a: b for a, b in ch.items() if a != "flags_used"})
    r["worst_margin"] = min(r[c] for c in r if "_margin_" in c); r["devloc_mean"] = (r["devloc_outside"] + r["devloc_inside"]) / 2
    rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "choice" not in k}, flush=True)
    pd.DataFrame(rows).to_csv(R6 / "dev.csv", index=False)
D = pd.DataFrame(rows); E = D[D.worst_margin > 0]
best = (E if len(E) else D).sort_values("devloc_mean", ascending=False).iloc[0]
json.dump({"view": best.view, "eraser": best.eraser, "eligible": bool(len(E) > 0), "worst_margin": float(best.worst_margin),
           "devloc_outside": float(best.devloc_outside), "devloc_inside": float(best.devloc_inside)}, open(R6 / "frozen_v4.json", "w"), indent=1)
print("FROZEN_V4", best.view, best.eraser, flush=True)
