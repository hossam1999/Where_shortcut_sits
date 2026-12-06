"""Round 7 development (README): PanDerm validation only (their split's val, re-split 4's val). Candidates from feats7.npy
(masked_zoom, ring_zoom) and the masked view of feats5 (D4, last-4 CLS+mean). Worst margin over their probe (W-F1, BACC, AUROC)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "arm_v3")]
import r5lib as L, armv3
R7 = L.RES / "round7"; R7.mkdir(exist_ok=True); ref = json.load(open(L.R5 / "frozen_arm.json"))["their_probe_val"]
F7 = np.load(L.W / "feats7.npy").astype(np.float32); Fm = np.asarray(L.F5[1, 1][:, 2:4]).reshape(len(L.df), -1).astype(np.float32)
V = {"masked": Fm, "masked_zoom": F7[:, 0], "ring_zoom": F7[:, 1]}
CANDS = [("masked_zoom",), ("masked", "masked_zoom"), ("ring_zoom",), ("masked", "ring_zoom"), ("masked_zoom", "ring_zoom"), ("masked",)]
def X(c): return np.concatenate([V[v] for v in c], 1)
if __name__ == "__main__":
    rows = []
    for c in CANDS:
        Xc = X(c); r = {"views": "+".join(c)}
        for sp in ("their", "rs4"):
            idx = L.split_idx(sp); y = {s: L.Y[idx[s]] for s in ("train", "val")}
            P, ch = armv3.fit({s: Xc[idx[s]] for s in ("train", "val")}, y, L.A_all[idx["train"]]); m = L.metrics(y["val"], P["val"])
            for k in ("wf1", "bacc", "auroc"): r[f"{sp}_margin_{k}"] = m[k] - ref[sp][k]
            r[f"{sp}_choice"] = f"{ch['cmc']},C={ch['C']}"
        r["worst_margin"] = min(v for k, v in r.items() if "_margin_" in k); rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True); pd.DataFrame(rows).to_csv(R7 / "dev.csv", index=False)
    D = pd.DataFrame(rows).sort_values("worst_margin", ascending=False); b = D.iloc[0]
    json.dump({"views": b.views, "worst_margin": float(b.worst_margin)}, open(R7 / "frozen_v7.json", "w"), indent=1); print("FROZEN_V7", b.views, round(b.worst_margin, 4), flush=True)
