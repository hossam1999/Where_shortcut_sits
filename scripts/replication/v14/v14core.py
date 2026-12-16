"""V14 core: the author's prototype v14.py (sha256 5bfa4e25...) unchanged except for the registered control modes of
Bank.evidence (mode="unmatched", mode="average"); the default mode="matched" path is byte-for-byte the prototype logic.
Reference implementation for V14. No file reads, scoring markers or GPU jobs.
Inputs are raw cached features, group keys and G+L probabilities for the same rows.
No test labels are required. See the brief for cross-fitting and reporting.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold

CAP = np.log(3.0)
PARTS = (slice(0,2048), slice(2048,4096), slice(4096,5632), slice(5632,7168))


def views(G, L):
    if G.shape != (len(L),1024) or L.shape != (len(G),7168):
        raise ValueError("Check cached pre-head G and V13 L dimensions")
    return (G,) + tuple(L[:, sl] for sl in PARTS)


def _valid_groups(groups, n):
    g = np.asarray(groups, dtype=str)
    if g.shape != (n,) or np.isin(np.char.lower(np.char.strip(g)),['','nan','none','<na>','nat']).any():
        raise ValueError("Require one verified group key per image")
    return g


def _norm(x, mu, sd):
    x = (np.asarray(x, dtype=np.float64)-mu)/sd
    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature")
    return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)).astype(np.float32)


def _prob(p):
    p = np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]<2 or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-6):
        raise ValueError("Invalid base probabilities")
    return p


def _pairs(sim, y, group, qgroup, a, b):
    # Stable ties rely on the documented sorted training image order.
    def candidates(c):
        ix = np.flatnonzero((y==c)&(group!=qgroup))
        seen, keep = set(), []
        for i in ix[np.argsort(-sim[ix],kind='stable')]:
            if group[i] not in seen:
                seen.add(group[i])
                keep.append(i)
            if len(keep)==16:
                break
        return np.asarray(keep,dtype=int)
    aa,bb = candidates(a), candidates(b)
    gap = np.abs(sim[aa,None]-sim[bb][None,:])
    u,v = np.where((gap<=0.025)&(group[aa,None]!=group[bb][None,:]))
    # Prefer the closest common neighborhood, then lower imbalance.
    order = np.lexsort((bb[v],aa[u],gap[u,v],-np.minimum(sim[aa[u]],sim[bb[v]])))
    chosen,used = [],set()
    for k in order:
        i,j = aa[u[k]],bb[v[k]]
        if group[i] in used or group[j] in used:
            continue
        used.update((group[i],group[j]))
        chosen.append((i,j))
        if len(chosen)==5:
            break
    return np.asarray(chosen,dtype=int).reshape(-1,2)


def _pairs_unmatched(sim, y, group, qgroup, a, b):
    """Control: the same per-class candidate lists, nearest-first, paired by rank with no similarity matching (at most 5 pairs,
    no repeated groups)."""
    def candidates(c):
        ix = np.flatnonzero((y==c)&(group!=qgroup))
        seen, keep = set(), []
        for i in ix[np.argsort(-sim[ix],kind='stable')]:
            if group[i] not in seen:
                seen.add(group[i])
                keep.append(i)
            if len(keep)==16:
                break
        return keep
    aa,bb = candidates(a), candidates(b)
    chosen,used,ia,ib = [],set(),0,0
    while len(chosen)<5 and ia<len(aa) and ib<len(bb):
        i,j = aa[ia],bb[ib]
        if group[i] in used: ia+=1; continue
        if group[j] in used or group[j]==group[i]: ib+=1; continue
        used.update((group[i],group[j])); chosen.append((i,j)); ia+=1; ib+=1
    return np.asarray(chosen,dtype=int).reshape(-1,2)


def concordance(masked, zoom):
    m,z = np.asarray(masked),np.asarray(zoom)
    return np.where(np.sign(m)==np.sign(z), np.sign(m)*np.minimum(abs(m),abs(z)),0.)


class Bank:
    """Build on one training partition. Supply blocks in G, PM, PZ, DM, DZ order."""
    def __init__(self, blocks, labels, groups):
        self.y = np.asarray(labels)
        n = len(self.y)
        if self.y.shape!=(n,) or not np.issubdtype(self.y.dtype,np.integer) or n<1:
            raise ValueError("Integer class indices needed")
        self.groups = _valid_groups(groups,n)
        if len(blocks)!=5 or any(x.ndim!=2 or len(x)!=n for x in blocks):
            raise ValueError("Mismatched bank blocks")
        self.stats = [(np.mean(x,0,dtype=float),np.maximum(np.std(x,0,dtype=float),1e-6)) for x in blocks]
        self.x = [_norm(x,*s) for x,s in zip(blocks,self.stats)]

    def evidence(self, query, groups, p, mode="matched"):
        if mode not in ("matched","unmatched","average"):
            raise ValueError(mode)
        p = _prob(p)
        if not np.array_equal(np.unique(self.y),np.arange(p.shape[1])):
            raise ValueError("Check fold class coverage and ordering")
        g = _valid_groups(groups,len(p))
        if len(query)!=5 or any(x.shape!=(len(p),t.shape[1]) for x,t in zip(query,self.x)):
            raise ValueError("Mismatched query blocks")
        q = [_norm(x,*s) for x,s in zip(query,self.stats)]
        top = np.argsort(-p,axis=1,kind='stable')[:,:2]
        n = len(p)
        count = np.zeros(n,int)
        diff = np.zeros((n,2))
        for start in range(0,n,128):
            scores = q[0][start:start+128] @ self.x[0].T
            for i,sim in enumerate(scores,start):
                pairs = (_pairs_unmatched if mode=="unmatched" else _pairs)(sim,self.y,self.groups,g[i],*top[i])
                count[i] = len(pairs)
                if count[i]<3:
                    continue
                a,b = pairs.T
                # Positive means evidence for the runner-up.
                ds = [(x[b]-x[a]) @ f[i] for x,f in zip(self.x[1:],q[1:])]
                diff[i] = np.median([(ds[0]+ds[2])/2,(ds[1]+ds[3])/2],axis=1)
        raw = diff.mean(1) if mode=="average" else concordance(*diff.T)
        return dict(raw=raw, masked=diff[:,0], zoom=diff[:,1], pairs=count)


def fit_strength(p, y, raw):
    """Use only out-of-fold training predictions and their corresponding features."""
    p = _prob(p)
    y,raw = np.asarray(y),np.asarray(raw,dtype=float)
    if y.shape!=raw.shape or y.shape!=(len(p),) or not np.isfinite(raw).all() or not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>=p.shape[1]).any():
        raise ValueError("Invalid calibration data")
    active = np.abs(raw[raw!=0])
    scale = max(float(np.median(active)),1e-6) if active.size else 1.
    a,b = np.argsort(-p,axis=1,kind='stable')[:,:2].T
    keep = (y==a)|(y==b)
    if not keep.any() or not active.size:
        return dict(scale=scale,beta=0.)
    lp = np.log(np.maximum(p,1e-300))
    r = np.arange(len(p))
    margin = lp[r,a]-lp[r,b]
    sign = np.where(y==a,1.,-1.)
    f = np.tanh(raw/scale)
    def loss(beta):
        return np.logaddexp(0.,(-sign*(margin-beta*f))[keep]).mean()+0.002*(beta/CAP)**2
    sol = minimize_scalar(loss,method='bounded',bounds=(0.,CAP),options={'xatol':1e-10})
    if not sol.success:
        raise RuntimeError(sol.message)
    beta = float(min((0.,sol.x,CAP),key=loss))
    return dict(scale=scale,beta=beta)


def adjust(p, raw, scale, beta):
    p = _prob(p)
    raw = np.asarray(raw,float)
    if not (0<=beta<=CAP and np.isfinite(scale) and scale>0 and raw.shape==(len(p),) and np.isfinite(raw).all()):
        raise ValueError("Invalid correction")
    a,b = np.argsort(-p,axis=1,kind='stable')[:,:2].T
    d = beta*np.tanh(raw/scale)
    r = np.arange(len(p))
    lp = np.log(np.maximum(p,1.e-300))
    lp[r,a] -= d/2
    lp[r,b] += d/2
    out = softmax(lp,axis=1)
    out[d==0] = p[d==0]
    return out


def crossfit(blocks, y, groups, predict_fold, modes=("matched",)):
    """Training rows only. Callback fits the base on i and predicts j, returning probabilities.
    Block rows must already be sorted by stable training key. Indices are relative to this array.
    """
    y = np.asarray(y)
    groups = _valid_groups(groups,len(y))
    p = np.zeros((len(y),len(np.unique(y))))
    raw = {m: np.zeros(len(y)) for m in modes}
    seen = np.zeros(len(y),int)
    fold_of = np.full(len(y),-1)
    folds = StratifiedGroupKFold(5,shuffle=True,random_state=14)
    for k,(i,j) in enumerate(folds.split(np.zeros(len(y)),y,groups)):
        if np.intersect1d(groups[i],groups[j]).size:
            raise ValueError("Group leakage")
        bank = Bank([x[i] for x in blocks],y[i],groups[i])
        pred = _prob(predict_fold(i,j))
        if pred.shape!=(len(j),p.shape[1]):
            raise ValueError("Bad fold probability dimensions")
        p[j] = pred
        for m in modes:
            raw[m][j] = bank.evidence([x[j] for x in blocks],groups[j],pred,mode=m)['raw']
        seen[j] += 1
        fold_of[j] = k
    if not (seen==1).all():
        raise ValueError("Incomplete folds")
    if modes == ("matched",):
        return fit_strength(p,y,raw["matched"]), p, raw["matched"]
    return {m: fit_strength(p,y,raw[m]) for m in modes}, p, raw, fold_of
