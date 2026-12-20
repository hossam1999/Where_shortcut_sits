"""Exploratory validation-only pilot. No model training, test reader or network."""
import argparse
import hashlib
import io
import json
import pathlib
import warnings
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

K = 9
SEED = 20261220
ARMS = ("t4", "r0", "r7")
REQUIRED = set(ARMS) | {"split","partition","class_names","y","image","lesion"}
STRENGTH = 0.50
RECALL = 0.05
PRIOR = 16.0

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def probabilities(p, n):
    p = np.asarray(p, dtype=float)
    require(p.shape == (n, K) and np.all(np.isfinite(p)), "invalid probability matrix")
    require(np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1, atol=1e-6, rtol=0), "need normalized probabilities")
    return p

def check(d, split):
    require(set(d.keys()) == REQUIRED, "unexpected or missing keys")
    require(str(d["partition"].item()) == "validation" and str(d["split"].item()) == split, "wrong partition/split")
    y = d["y"]
    require(y.ndim == 1 and y.dtype.kind in "iu" and set(y.tolist()) == set(range(K)), "need integer labels 0..8 with full coverage")
    for k, n in (("class_names", K), ("image", len(y)), ("lesion", len(y))):
        a = d[k]
        require(a.shape == (n,) and a.dtype.kind == "U" and all(t.strip().lower() not in ("","na","nan","none","null") for t in a), "invalid "+k)
        if k != "lesion":
            require(len(np.unique(a)) == n, "duplicate "+k)
    for k in ARMS:
        probabilities(d[k], len(y))

def counts(y, pred):
    cm = np.bincount(K*y.astype(int)+pred, minlength=K*K).reshape(K,K)
    return cm.sum(1), cm.sum(0), cm.diagonal()

def stats(y, pred):
    n, m, tp = counts(y,pred)
    require(np.all(n > 0), "class missing in scoring set")
    return np.array([np.average(2*tp/(n+m),weights=n), np.mean(tp/n)])

def coefficients(y, p):
    # One damped marginal-utility update around the original argmax.
    n,m,tp = counts(y,p.argmax(1))
    require(np.all(n > 0), "class missing in calibration fold")
    pi = n / n.sum()
    q = m / n.sum()
    f = 2*tp/(n+m)
    alpha = n/(n+PRIOR)
    factor = 2*pi/(pi+q)
    slope = (1-RECALL)*factor + RECALL/(K*pi)
    offset = -(1-RECALL)*factor*f/2
    # Shrink the entire adjustment toward base utility p - mean(F1)/2.
    # Add the same constant to every target utility before interpolation.
    a = 1 + STRENGTH*alpha*(slope-1)
    b = STRENGTH*alpha*(offset+(1-RECALL)*np.dot(pi,f)/2)
    require(np.all(a>0) and np.all(np.isfinite(a+b)), "nonpositive or invalid slope")
    return a,b

def assess(d):
    idx = np.argsort(d["image"])
    y,g = d["y"][idx],d["lesion"][idx]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        parts = list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(y,y,g))
    hits = np.zeros(len(y),int)
    for a,b in parts:
        require(not np.intersect1d(g[a],g[b]).size, "group overlap")
        hits[b] += 1
    require(np.all(hits == 1), "invalid fold coverage")
    out = {}
    for name in ARMS:
        p = probabilities(d[name][idx],len(y))
        std = p.argmax(1)
        new = np.full(len(y),-1)
        for a,b in parts:
            slope,offset = coefficients(y[a],p[a])
            new[b] = (p[b]*slope+offset).argmax(1)
        require(np.all(new>=0), "missing decisions")
        out[name] = {"base":stats(y,std).tolist(),"rule":stats(y,new).tolist(),
            "changed":int(np.sum(std!=new)),"fixed":int(np.sum((new==y)&(std!=y))),
            "broken":int(np.sum((new!=y)&(std==y))),
            "class_recall_change":((counts(y,new)[2]-counts(y,std)[2])/np.bincount(y)).tolist()}
    return out

def summarize(rows):
    require(len(rows)==5,"need all five splits")
    col = lambda name,method: np.asarray([r[name][method] for r in rows])
    t = col("t4","rule")
    base = col("t4","base")
    delta = t-base
    paired = {}
    for name in ARMS:
        for kind in ("base","rule"):
            paired[name+"_"+kind] = (t-col(name,kind)).mean(0).tolist()
    checks = {
        "weighted_f1_improvement_at_least_0.010": bool(delta[:,0].mean()>=.010),
        "balanced_accuracy_improvement_at_least_0.030": bool(delta[:,1].mean()>=.030),
        "weighted_f1_up_at_least_4_of_5": bool((delta[:,0]>0).sum()>=4),
        "no_weighted_f1_loss_above_0.010_in_any_split": bool(delta[:,0].min()>=-.010),
        "beats_same_rule_on_r0_and_r7_in_mean_weighted_f1": bool(min(paired["r0_rule"][0],paired["r7_rule"][0])>0),
        "weighted_f1_gap_vs_raw_r0_at_least_0.025": bool(paired["r0_base"][0]>=.025)
    }
    return {"metric_order":["weighted_f1","balanced_accuracy"],"mean_candidate_minus_reference":paired,
            "checks":checks,"verdict":"REVIEW ONLY" if all(checks.values()) else "STOP"}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=pathlib.Path)
    args = ap.parse_args()
    rows, digests, labels = [], {}, None
    for i in range(5):
        split = "rs"+str(i)
        data = (args.directory/(split+"_validation.npz")).read_bytes()
        digests[split]=hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data),allow_pickle=False) as d:
            check(d,split)
            current = d["class_names"].tolist()
            require(labels is None or labels==current,"inconsistent class order")
            labels = current
            rows.append(assess(d))
    print(json.dumps({"validation_only": True,"class_names":labels,"input_sha256":digests,
            "splits":rows,**summarize(rows)},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
