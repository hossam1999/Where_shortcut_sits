"""Paired assessment on locked predictions. Input rows must be aligned by unique image ID."""
import numpy as np
from v16 import identifiers, labels

PROTOCOLS = ("HAM","PAD","PAD_grouped")
CORE = ("Open","DermLIP_ViT","DermLIP_PanDerm","G","GL","GL_at_A","V13_A","V14")


def compare(y, groups, probabilities, folds=None, draws=10000, seed=20261215):
    """Stratify patient resampling by fold for grouped OOF. Fixed predictions only."""
    y=labels(y)
    n=len(y)
    _,ids=np.unique(identifiers(groups,n),return_inverse=True)
    group_count=ids.max()+1
    sizes=np.bincount(ids)
    if folds is None:
        folds=np.zeros(n,dtype=int)
    folds=np.asarray(folds)
    if folds.shape!=(n,) or folds.dtype.kind not in "iu":
        raise ValueError("Invalid fold indices")
    fold_ids=np.zeros(group_count,dtype=int)
    fold_ids[ids]=folds
    if np.any(fold_ids[ids]!=folds):
        raise ValueError("Group present in multiple held-out folds")
    strata=[np.flatnonzero(fold_ids==k) for k in np.unique(folds)]
    if "V16" not in probabilities or len(probabilities)<2:
        raise ValueError("Missing candidate or reference")
    names=["V16"]+sorted(set(probabilities)-{"V16"})
    hits=[]
    for name in names:
        p=np.asarray(probabilities[name],float)
        if (p.shape!=(n,int(y.max())+1) or not np.isfinite(p).all()
             or p.min()<0 or not np.allclose(p.sum(1),1,atol=1e-6)):
            raise ValueError("Invalid probability table for "+name)
        hits.append((p.argmax(1)==y).astype(int))
    hits=np.column_stack(hits)
    diff=hits[:,[0]]-hits[:,1:]
    by_group=np.zeros((group_count,diff.shape[1]),dtype=np.int64)
    np.add.at(by_group,ids,diff)
    rng=np.random.default_rng(seed)
    dist=np.zeros((draws,diff.shape[1]))
    equal_patient=np.zeros_like(dist)
    for start in range(0,draws,128):
        end=min(draws,start+128)
        take=np.hstack([rng.choice(s,size=(end-start,len(s))) for s in strata])
        mass=sizes[take]
        batch=by_group[take]
        dist[start:end]=batch.sum(1)/mass.sum(1)[:,None]
        equal_patient[start:end]=(batch/mass[:,:,None]).mean(1)
    rows=[]
    for j,name in enumerate(names[1:]):
        lo,hi=np.quantile(dist[:,j],[.025,.975])
        gl,gh=np.quantile(equal_patient[:,j],[.025,.975])
        p=min(1.,2*min(np.mean(dist[:,j]<=0),np.mean(dist[:,j]>=0)))
        rows.append(dict(comparator=name,n=n,groups=int(group_count),
                         v16_acc=hits[:,0].mean(),reference_acc=hits[:,j+1].mean(),
                         fixes=int((diff[:,j]>0).sum()),breaks=int((diff[:,j]<0).sum()),
                         delta=diff[:,j].mean(),low=lo,high=hi,p=p,
                         equal_group_delta=(by_group[:,j]/sizes).mean(),
                         equal_group_low=gl,equal_group_high=gh,
                         fold_mean_delta=np.mean([diff[folds==k,j].mean() for k in np.unique(folds)])))
    return rows


def verdict(tables, registered=CORE):
    """Single Holm family for all specified cells. Refuse incomplete results."""
    required=set(registered)
    if not set(CORE)<=required or set(tables)!=set(PROTOCOLS):
        raise ValueError("Incomplete protocol inventory")
    rows=[]
    for protocol in PROTOCOLS:
        assessments=tables[protocol]
        if len(assessments)!=len(required) or {r['comparator'] for r in assessments}!=required:
            raise ValueError("Incomplete comparisons for "+protocol)
        rows.extend(dict(r,protocol=protocol) for r in assessments)
    adjusted=0.
    for idx,row in enumerate(sorted(rows,key=lambda r:r["p"])):
        if not np.isfinite([row['p'],row['delta']]).all() or not 0<=row['p']<=1:
            raise ValueError("Invalid inference")
        adjusted=max(adjusted,min(1.,row['p']*(len(rows)-idx)))
        row['p_holm']=adjusted
        row['win']=bool(row['delta']>0 and adjusted<.05)
    return rows,all(r['win'] for r in rows)
