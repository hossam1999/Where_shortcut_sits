"""CSV copies of bcn20000.csv with the `split` column set to lesion-disjoint re-split k (same construction as lesion_split.py;
idx_test checked against the saved re-splits). Only the split column differs; images are not copied."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
W = Path("/workspace/data/p26_panderm"); RES = Path(__file__).resolve().parents[3] / "results/replication/panderm"
df = pd.read_csv(W / "bcn/BCN20000/bcn20000.csv"); Y = df.label.to_numpy()
folds = list(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0).split(np.zeros(len(df)), Y, df.lesion_id))
saved = np.load(RES / "lesion_split/resplits.npy", allow_pickle=True).item()
(W / "ft").mkdir(exist_ok=True)
for k in (0, 1, 2):
    s = np.array(["train"] * len(df), object); s[folds[k][1]] = "test"; s[folds[(k + 1) % 10][1]] = "val"
    assert np.array_equal(np.sort(folds[k][1]), np.sort(saved[k]["idx_test"]))
    tr, te = set(df.lesion_id[s == "train"]), set(df.lesion_id[s != "train"]); assert not tr & te
    d = df.copy(); d["split"] = s; d.to_csv(W / f"ft/resplit{k}.csv", index=False); print(k, pd.Series(s).value_counts().to_dict())
