"""Development only: candidates vs the official Open probe on the dev folds, same training rows (Open's train = 3 folds + its own
validation fold; candidates are fitted on those same 3 training folds).  python v17cmpopen.py <candidate>:<C> ..."""
import sys
import numpy as np
import v17dev as D
W = D.W
import os; SFX = os.environ.get("V17_FOLDS", ""); f = np.load(W / f"dev_folds{SFX}.npy"); po = np.load(W / f"open_dev_oof{SFX}.npy"); DD = D.data("PAD"); y = DD["y"]
print("Open", int((po.argmax(1) == y).sum()), "/", len(y))
for a in sys.argv[1:]:
    n, C = a.split(":"); p = np.zeros_like(po)
    for k in range(5):
        tr = np.flatnonzero((f != k) & (f != (k + 1) % 5)); te = np.flatnonzero(f == k); p[te] = D.fit_predict(D.SPECS[n], DD, tr, te, float(C))
    a_ok = p.argmax(1) == y; o_ok = po.argmax(1) == y
    print(n, C, int(a_ok.sum()), "fixes", int((a_ok & ~o_ok).sum()), "breaks", int((~a_ok & o_ok).sum()), flush=True)
