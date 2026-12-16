"""Development only (non-test rows): hierarchical keratinocyte specialist.  Stage 1: a base spec (all 6 classes).  Stage 2: images
predicted ACK / BCC / SCC (labels 2 / 1 / 4) are re-decided by a specialist fitted only on training rows of those 3 classes.
python v21spec.py <base>:<C> <specialist>:<C> [grouped|image]"""
import sys
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
import v17dev as D
from probe import BlockProbe
KER = np.array([1, 2, 4])
DD = D.data("PAD"); y = DD["y"]
b, bc = sys.argv[1].split(":"); s, sc = sys.argv[2].split(":"); mode = sys.argv[3] if len(sys.argv) > 3 else "grouped"
sp = StratifiedKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y) if mode == "image" else StratifiedGroupKFold(5, shuffle=True, random_state=17).split(np.zeros(len(y)), y, DD["cl"])
p1 = np.zeros((len(y), 6)); p2 = np.zeros((len(y), 6))
for i, j in sp:
    p = D.fit_predict(D.SPECS[b], DD, i, j, float(bc)); p1[j] = p
    ik = i[np.isin(y[i], KER)]; spec = D.SPECS[s]; m = BlockProbe(D.weights(spec), float(sc), maxiter=500)
    yk = np.searchsorted(KER, y[ik]); m.fit(D.blocks_for(spec, DD, ik, spec.get("train_view", 0)), yk)
    q = m.predict_proba(D.blocks_for(spec, DD, j, "mean" if spec.get("tta") == "feat" else 0))
    mass = p[:, KER].sum(1, keepdims=True); pp = p.copy(); pp[:, KER] = mass * q; p2[j] = pp
a1 = p1.argmax(1) == y; a2 = p2.argmax(1) == y
print(mode, "base", b, bc, int(a1.sum()), "| hierarchical with", s, sc, int(a2.sum()), "fixes", int((a2 & ~a1).sum()), "breaks", int((a1 & ~a2).sum()), flush=True)
