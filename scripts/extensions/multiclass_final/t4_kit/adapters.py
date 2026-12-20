"""Agent hooks for the existing gated CPU runner. No implicit runs, downloads or writes.
Call in a fresh process using the A8 module paths. Callbacks own private checkpoints.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import bench as B
from bench import require

def norm_ids(names):
    # Use P16 stems, reject collisions. Never align by order alone.
    require(not pd.isna(names).any(),'null ID')
    keys=np.asarray([Path(str(t)).stem for t in names],dtype=str)
    require(len(set(keys))==len(keys) and all(keys),'ID collision')
    return keys

def align(a,ids,field='image',stem=True):
    x=a.copy()
    require(not x[field].isna().any(),'null key')
    x.index=norm_ids(x[field]) if stem else x[field].astype(str).to_numpy()
    require(x.index.is_unique and len(ids)==len(set(ids)) and set(x.index)==set(ids),'key mismatch')
    return x.loc[list(ids)]

def cbd_manifest(root,stage,priv):
    """Run in the existing A8 import context. No training or test metrics."""
    cfg=pd.DataFrame(json.loads((root/'results/extensions/a7_a8_pad/choices_a8_p3.json').read_text())['choices'])
    cfg=cfg.loc[(cfg.dataset=='cbd')&(cfg.arm=='T4')].set_index('split')
    require(len(cfg)==5 and cfg.index.is_unique,'T4 settings')
    raw=stage.a8_raw_splits('cbd')
    require(len(raw)==5,'splits')
    data_dir=priv/'p16_cbdebug'
    manifest=[]
    for k,r in enumerate(raw,1):
        key='split'+str(k)
        c=cfg.loc[key]
        require(r['split']==key and c.status=='ok' and c['C']==.3 and
                c['lambda']==(1. if k<=3 else .01),'frozen P3 choice mismatch')
        parts=[]
        for s,role,num in [('train','tr',1822),('val','va',154),('test','te',618)]:
            d=pd.read_csv(data_dir/f'split{k}_{s}.csv',usecols=['image','label'])
            require(len(d)==num and set(d.label)=={0,1},'P16 counts or class')
            d.index=norm_ids(d.image)
            j=r[role]
            use=norm_ids(r['ids'][j])
            require(set(use)<=set(d.index) and np.array_equal(r['y'][j],d.loc[use].label.to_numpy()),
                    'P3 rows outside P16 partition or label mismatch')
            parts.append(d)
        require(len(set().union(*(set(d.index) for d in parts)))==2594,'P16 overlap')
        require(len(r['te'])==[565,570,568,567,566][k-1],'P3 reference coverage')
        ids=parts[-1].index.to_numpy(dtype=str)
        manifest.append((k,r,c,ids,parts[-1].label.to_numpy(dtype=int)))
    return manifest

def cbd_fold(item,root,stage,core,private_a8,restore=None):
    """Only after a new score marker. 'restore' returns predict(blocks) for the verified old model.
    With no saved model, deterministically reconstruct the locked head and verify old probabilities.
    """
    k,raw,c,ids,y=item
    split=raw['split']
    if restore is None:
        S=stage.a8_sets('cbd',[raw])[0]
        h,tf,_=stage.fit8('T4',S,float(c['C']),float(c['lambda']))
        require(core.material_failure(h) is None,'frozen T4 fit failed')
        predict=lambda blocks:h.predict_proba(tf(blocks))[:,1]
    else:
        predict=restore(split)
    prev=pd.read_csv(private_a8/'a8_p3_predictions_cbd.csv.gz')
    prev=prev.loc[(prev.arm=='T4')&(prev['split']==split)&(prev.test=='clean')&(prev.position=='clean')]
    old=norm_ids(raw['ids'][raw['te']])
    prev=align(prev,old)
    old_score=predict(raw['clean'](raw['te']))
    require(np.array_equal(prev.label.to_numpy(),raw['y'][raw['te']]) and
            np.max(np.abs(prev.p1.to_numpy()-old_score))<1e-9,'P3 parity failed')
    # Same original cbd224 features, no disc eligibility filter. Do not use cbdebug.npz.
    old_ids=set(old)
    need=np.array([i for i in ids if i not in old_ids],dtype=str)
    extra=predict(stage._w('cbd224',need))
    p=pd.Series(np.r_[prev.p1.to_numpy(),extra],index=np.r_[old,need]).loc[ids].to_numpy()
    t=pd.read_csv(root/'results/replication/cbdebug/cbdebug_scores.csv.gz')
    t=t.loc[(t['split']==k)&(t.method=='CBDebug')]
    require(len(t)==3*len(ids) and set(t.seed)=={1,2,3},'P16 seeds')
    arr=[]
    for seed in (1,2,3):
        a=align(t.loc[t.seed==seed],ids)
        require(np.array_equal(y,a.label.to_numpy()),'P16 label mismatch')
        arr.append(a.score.to_numpy(dtype=float))
    return ids,y,p,np.column_stack(arr)

def cbd_summary(folds,draws=10000):
    row=B.cbd_eval(folds,draws)
    require(abs(row['baseline']-0.4975853697414225)<1e-8,'P16 reference drift')
    return row

def bcn_manifest(common):
    d=common.load_df()
    require(d.image.is_unique and d.image.notna().all() and d.lesion_id.notna().all(),'BCN keys/groups')
    idx=common.split_idx(d,None,'released')
    require(len(d)==12413 and [len(idx[s]) for s in ('train','val','test')]==[9930,1241,1242],
            'released split counts')
    require(all(set(d.label.iloc[idx[s]])==set(range(9)) for s in idx),'9-class labels missing')
    g=d.lesion_id.to_numpy()
    require(np.isin(g[idx['test']],g[idx['train']]).sum()==1123,'expected released lesion overlap changed')
    tab=pd.read_csv(common.FE/'disc_table.csv')
    tab=align(tab,d.image.astype(str).to_numpy(),stem=False)
    require(tab.feasible.isin([0,1,False,True]).all() and tab.feasible.sum()==12131,'BCN eligibility')
    return d,idx,tab.feasible.to_numpy(bool)

def leace_state(x,y,a):
    """Same d x d map as A8. Return the low-rank factors for private persistence."""
    xr=x.copy()
    ar=a.astype(np.float64,copy=True)
    for c in np.unique(y):
        mask=(y==c)
        xr[mask]-=x[mask].mean(0)
        ar[mask]-=ar[mask].mean(0)
    n,d=x.shape
    s=xr.T@xr/n
    s=.9*s+.1*np.trace(s)/d*np.eye(d)
    ev,q=np.linalg.eigh(s)
    ev=np.clip(ev,1e-12,None)
    wh=(q/np.sqrt(ev))@q.T
    wi=(q*np.sqrt(ev))@q.T
    u,sig,_=np.linalg.svd(wh@(xr.T@ar/n),full_matrices=False)
    u=u[:,sig>1e-10*max(sig.max(),1e-30)]
    require(u.shape[1]>0,'no valid erasure direction')
    return dict(mu=x.mean(0),L=wh@u,R=u.T@wi)

def transform(blocks,state,core,train=False):
    z=np.concatenate(blocks,axis=1).astype(float,copy=False)
    cuts=np.cumsum([0]+[b.shape[1] for b in blocks])
    require(len(blocks)==4 and np.array_equal(cuts,state['cuts']),'W block mismatch')
    z=z-((z-state['mu'])@state['L'])@state['R']
    out=[z[:,i:j] for i,j in zip(cuts,cuts[1:])]
    h=core.PairHead(1.)
    if train:
        h.fit_stats(out)
        for j,(mu,sd) in enumerate(h.stats):
            state[f'mean{j}']=mu
            state[f'std{j}']=sd
    else:
        h.stats=[(state[f'mean{j}'],state[f'std{j}']) for j in range(4)]
    return h.features(out)

def develop_bcn(manifest,common,stage,core,guard,save_trial):
    """Validation only. guard() checks time & cost. save_trial(row, weights_or_None) persists private fits.
    All training originals have unit CE mass. Only complete triplets carry a consistency term.
    """
    d,idx,feas=manifest
    tr=idx['train']; va=idx['val']
    names=d.image.astype(str).to_numpy()
    y=d.label.iloc[tr].to_numpy(dtype=int)
    yv=d.label.iloc[va].to_numpy(dtype=int)
    good=feas[tr]
    orig,w,pairs=B.prepare(y,good)
    flags,missing=common.flags(d.iloc[tr])
    A=np.column_stack((np.arange(len(orig))>=len(tr),flags[orig])).astype(int)
    used=common.eligible(A,y[orig])
    require(0 in used,'presence column ineligible')
    guard()
    cl=stage._w('bcn',names[tr])
    di=stage._w('bcnloc_inside',names[tr[good]])
    do=stage._w('bcnloc_outside',names[tr[good]])
    blocks=[np.concatenate(t) for t in zip(cl,di,do)]
    del cl,di,do
    state=leace_state(np.concatenate(blocks,1),y[orig],A[:,used])
    state.update(cuts=np.cumsum([0]+[b.shape[1] for b in blocks]),flags=np.asarray(used),
                 missing=np.array(missing.sum()),n_triplets=np.array(len(pairs)))
    x=transform(blocks,state,core,train=True)
    del blocks
    xv=transform(stage._w('bcn',names[va]),state,core)
    trials=[]
    best=None
    for la,c in B.GRID:
        guard()
        t={'C':c,'lambda':la}
        mat=None
        try:
            mat,steps=B.fit(x,y[orig],w,pairs,len(tr),9,c,la)
            pred=B.predict(xv,mat)
            require(np.isfinite(pred).all(),'nonfinite validation')
            t.update(wf1=B.wf1(yv,pred),n_iter=steps)
            rank=(-t['wf1'],la,c)
            if best is None or rank<best[0]:
                best=(rank,mat)
        except ArithmeticError as e:
            t.update(wf1=None,failed=str(e))
        trials.append(t)
        save_trial(t,mat)
    choice=B.choose(trials)
    state.update(mat=best[1],C=np.array(choice['C']),lam=np.array(choice['lambda']))
    return choice,trials,state

def bcn_score(manifest,root,stage,core,state):
    """Only after freezing state and claiming a unique marker. Return arrays for private checkpointing."""
    d,idx,_=manifest
    test=d.iloc[idx['test']]
    names=test.image.astype(str).to_numpy()
    y=test.label.to_numpy(int)
    lesions=test.lesion_id.to_numpy(dtype=str)
    ref=align(pd.read_csv(root/'results/replication/panderm/lp/bcn20000.csv'),names,'filename',stem=False)
    require(np.array_equal(y,ref.true_label.to_numpy()),'P26 labels')
    base=ref[[f'probability_class_{k}' for k in range(9)]].to_numpy(float)
    x=transform(stage._w('bcn',names),state,core)
    trial=B.predict(x,state['mat'])
    return names.astype(str),y,lesions,trial,base

def bcn_summary(data,draws=10000):
    _,y,g,p,base=data
    point=B.metrics(y,base,np.ones((1,len(y))))[0]
    require(np.allclose(point,[.766855,.646680,.951398,.841727],atol=1e-5,rtol=0),'P26 metric drift')
    return B.bcn_eval(y,g,p,base,draws)
