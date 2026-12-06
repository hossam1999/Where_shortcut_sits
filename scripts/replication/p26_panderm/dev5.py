"""Round 5 development (README): validation only — no test metric is computed. Per split, the arm's own choices (mask_cmc,
C / MLP weight decay + epoch) are made on that split's validation by mean(W-F1, BACC, AUROC). Recipe (pooling x TTA x head)
selection, amended 2026-12-06 before any test scoring: maximise the WORST margin over PanDerm's own probe (their
train_linear_probe refitted on train only, their LP feature) across W-F1, BACC, weighted AUROC on both validation sets that are
never a test set (their split's val; re-split 4's val = fold 5). Writes round5/dev_val_grid.csv + frozen_arm.json."""
import itertools, json, sys, time
import numpy as np, pandas as pd, torch
import r5lib as L
sys.path.insert(0, "/workspace/third_party/PanDerm/classification")
from panderm_model.downstream.eval_features.linear_probe import train_linear_probe
SETS = ("their", "rs4"); MET = ("wf1", "bacc", "auroc"); Fp = np.load(L.W / "feats.npz")["panderm_plain"]
ref = {}
for sp in SETS:
    idx = L.split_idx(sp)
    clf = train_linear_probe(torch.tensor(Fp[idx["train"]]), torch.tensor(L.Y[idx["train"]]), None, None, max_iter=1000, verbose=False, seed=0)
    ref[sp] = L.metrics(L.Y[idx["val"]], clf.predict_proba(torch.tensor(Fp[idx["val"]])).detach().cpu().numpy()); print("theirs val", sp, ref[sp], flush=True)
rows = []
for pool, tta in itertools.product(L.POOLS, ("off", "d4")):
    X = L.feats(pool, tta)
    for head in ("lr", "mlp"):
        for sp in SETS:
            t = time.time(); idx = L.split_idx(sp); v, ch, _, Pv = L.fit_arm(idx, pool, tta, head, X); m = L.metrics(L.Y[idx["val"]], Pv)
            rows.append({"pool": pool, "tta": tta, "head": head, "split": sp, "val_score": v, **{f"{k}": m[k] for k in MET},
                         **{f"margin_{k}": m[k] - ref[sp][k] for k in MET}, **ch})
            print(pool, tta, head, sp, {k: round(m[k] - ref[sp][k], 4) for k in MET}, ch, f"{time.time() - t:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(L.R5 / "dev_val_grid.csv", index=False)
G = pd.DataFrame(rows); G["worst"] = G[[f"margin_{k}" for k in MET]].min(1)
g = G.groupby(["pool", "tta", "head"]).worst.min().sort_values(ascending=False); print(g.round(4).to_string())
pool, tta, head = g.index[0]
json.dump({"pool": pool, "tta": tta, "head": head, "worst_val_margin": float(g.iloc[0]), "their_probe_val": ref, "v2_equivalent": "pool=cls,tta=off,head=lr"},
          open(L.R5 / "frozen_arm.json", "w"), indent=1); print("FROZEN", pool, tta, head, flush=True)
