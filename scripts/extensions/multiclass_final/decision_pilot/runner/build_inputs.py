"""Assemble rs{k}_validation.npz exactly as the README specifies (lesion = verified exact-duplicate group)."""
import json, numpy as np, pandas as pd, sys
I = "/workspace/data/extensions/t4_9_decision_pilot_work/inputs"; O = "/workspace/data/extensions/t4_9_decision_pilot_work/val"
import os; os.makedirs(O, mode=0o700, exist_ok=True)
df = pd.read_csv("/workspace/data/p26_panderm/bcn/BCN20000/bcn20000.csv")
names = df.groupby("label").diagnosis.first().sort_index(); assert list(names.index) == list(range(9))
cls = np.asarray(names.tolist(), dtype=str)
for k in range(5):
    sp = f"rs{k}"; t = np.load(f"{I}/t4_{sp}.npz"); r = np.load(f"{I}/refit_{sp}.npz")
    o = pd.Series(np.arange(len(r["image"])), index=r["image"]); assert o.index.is_unique and set(o.index) == set(t["image"])
    j = o.loc[t["image"]].to_numpy(); assert np.array_equal(r["y"][j], t["y"])
    P = {}
    for a, M in (("t4", t["t4"]), ("r0", r["r0"][j]), ("r7", r["r7"][j])):
        M = np.clip(np.asarray(M, np.float64), 0, 1); s = M.sum(1, keepdims=True); assert np.allclose(s, 1, atol=1e-4), (sp, a, np.abs(s - 1).max())
        P[a] = M / s
    np.savez(f"{O}/{sp}_validation.npz", split=np.array(sp), partition=np.array("validation"), image=np.asarray(t["image"], dtype=str),
             lesion=np.asarray(t["group"], dtype=str), class_names=cls, y=t["y"].astype(np.int64), **P)
    print(sp, len(t["y"]), np.bincount(t["y"], minlength=9).tolist())
print(cls.tolist())
