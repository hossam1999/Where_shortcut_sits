"""Validation-only refits of E1's R0 (PanDerm probe) and R7 (v7L), exact E1 code path (common.fit_arm), rs0-rs4.
Only the train and val partitions are passed in; no test features are loaded into the fit, no test probabilities exist."""
import sys, json, hashlib, numpy as np
sys.path.insert(0, "/workspace/wt_ext/scripts/replication/v7l_p1")
import common as C
OUT = "/workspace/data/extensions/t4_9_decision_pilot_work/inputs"
def sha(p):
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
df = C.load_df(); fo = C.fold_ids(df); A, _ = C.flags(df); Y = df.label.to_numpy()
Lp = np.load(C.FE / "lp.npy").astype(np.float32); V7 = np.load(C.FE / "v7.npy").astype(np.float32)
import pandas as pd
ch = pd.read_csv(C.RES / "chosen.csv"); ch = ch[(ch.experiment == "E1")]
rec = {"lp_sha256": sha(C.FE / "lp.npy"), "v7_sha256": sha(C.FE / "v7.npy"), "feature_order_sha256": sha(C.FE / "feature_order.csv"), "splits": {}}
assert (pd.read_csv(C.FE / "feature_order.csv").image.to_numpy() == df.image.to_numpy()).all()
for k in range(5):
    sp = f"rs{k}"; idx = C.split_idx(df, fo, sp); tv = {s: idx[s] for s in ("train", "val")}
    y = {s: Y[i] for s, i in tv.items()}
    Xl = {s: Lp[i] for s, i in tv.items()}; Xv = {s: V7[i] for s, i in tv.items()}
    P0, c0 = C.fit_arm("R0", Xl, Xv, y, A[idx["train"]])
    P7, c7 = C.fit_arm("R7", Xl, Xv, y, A[idx["train"]])
    assert set(P0) == set(P7) == {"train", "val"}
    e = ch[(ch.arm == "R7") & (ch.split == sp)].iloc[0]
    r = {"R7_C": c7["C"], "R7_C_E1": float(e.C), "R7_val_score": c7["val_score"], "R7_val_score_E1": float(e.val_score),
         "R7_flags": c7["flags_used"], "n_val": int(len(idx["val"]))}
    r["R7_match"] = bool(np.isclose(r["R7_C"], r["R7_C_E1"]) and abs(r["R7_val_score"] - r["R7_val_score_E1"]) < 1e-6)
    rec["splits"][sp] = r; print(sp, r, flush=True)
    np.savez(f"{OUT}/refit_{sp}.npz", image=np.asarray(df.image.to_numpy()[idx["val"]], dtype=str), y=Y[idx["val"]].astype(int),
             r0=P0["val"].astype(np.float64), r7=P7["val"].astype(np.float64))
json.dump(rec, open(f"{OUT}/refit_provenance.json", "w"), indent=1)
