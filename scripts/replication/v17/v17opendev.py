"""Development only (non-test rows): official DermFM-Zero-Open probe on the v17 dev folds (5-fold patient-grouped over E7 train+val,
seed 17; fold k = held out, fold k+1 = the probe's validation, rest = training).  Saves out-of-fold probabilities so v17 candidates
can be compared with Open on identical training rows (v17dev.compare_open)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REP = HERE.parent
sys.path[:0] = [str(HERE), str(REP / "v13"), str(REP / "v11"), str(REP / "v8"), str(REP / "v7l_p1")]
import v13 as V, v13open, e7
from sklearn.model_selection import StratifiedGroupKFold
W = Path("/workspace/data/v17"); (W / "cv").mkdir(parents=True, exist_ok=True)


MODE = sys.argv[1] if len(sys.argv) > 1 else "grouped"     # "image": E7-like folds (image-level, patients may cross folds)


def folds():
    from sklearn.model_selection import StratifiedKFold
    d = V.e7_meta("PAD"); d = d[d.split != "test"].reset_index(drop=True); y = d.label.to_numpy(); f = np.full(len(d), -1)
    sp = StratifiedKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y) if MODE == "image" else \
        StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y, d.cluster.astype(str))
    for k, (_, j) in enumerate(sp): f[j] = k
    return d, f


if __name__ == "__main__":
    d, f = folds(); names = d.image.to_numpy(); K = int(d.label.max()) + 1; oof = np.full((len(d), K), np.nan)
    for k in range(5):
        sp = np.where(f == k, "test", np.where(f == (k + 1) % 5, "val", "train")); csv = W / "cv" / f"dev{MODE}{k}.csv"
        d.assign(split=sp)[["image_path", "label", "split", "diag"]].to_csv(csv, index=False)
        _, pr = v13open.their(str(csv), f"v17dev{MODE}{k}"); oof[f == k] = e7.probs_of(pr, names[f == k]); print("fold", k, flush=True)
    sfx = "" if MODE == "grouped" else "_image"; np.save(W / f"open_dev_oof{sfx}.npy", oof); np.save(W / f"dev_folds{sfx}.npy", f)
    print("OPEN_DEV correct", int((oof.argmax(1) == d.label.to_numpy()).sum()), "/", len(d), flush=True)
