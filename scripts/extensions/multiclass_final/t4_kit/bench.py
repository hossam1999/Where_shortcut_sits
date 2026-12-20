"""Numerical helpers. No file or network operations. Private arrays stay with the caller."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

SEED = 20261220
GRID = tuple((la,c) for la in (0.01,0.1) for c in (0.3,3.,30.))
KEYS = ('weighted_f1','balanced_accuracy','weighted_ovr_auroc','weighted_average_precision')

def require(flag, reason):
    if not flag:
        raise ValueError(reason)

def prepare(y, eligible):
    """Order = all originals, then feasible inside, then feasible outside."""
    y=np.asarray(y)
    eligible=np.asarray(eligible)
    require(y.ndim==1 and y.dtype.kind in 'iu' and eligible.dtype.kind=='b'
            and eligible.shape==y.shape and eligible.any(), 'labels/feasibility')
    f=np.flatnonzero(eligible)
    n=len(y)
    orig=np.r_[np.arange(n),f,f]
    pairs=np.stack((f,n+np.arange(len(f)),n+len(f)+np.arange(len(f))),axis=1)
    w=1./np.bincount(orig)[orig]
    return orig, w, pairs

def objective(p,x,y,w,pairs,N,K,C,lam):
    """N times loss. The penalty averages over unordered pairs of classes."""
    d=x.shape[1]
    mat=p.reshape(d+1,K)
    W,b=mat[:-1],mat[-1]
    z=x@W+b
    lse=logsumexp(z,axis=1)
    j=np.arange(len(y))
    val=w@(lse-z[j,y])+np.sum(W**2)/(2*C)
    r=np.exp(z-lse[:,None])
    r[j,y]-=1.
    r*=w[:,None]
    # sum over unordered class pairs = K times squared norm after centering
    if lam:
        a,i,o=pairs.T
        for other in (i,o):
            diff=z[a]-z[other]
            diff-=diff.mean(axis=1,keepdims=True)
            val+=lam/(K-1)*np.sum(diff**2)
            delta=(2*lam/(K-1))*diff
            r[a]+=delta
            r[other]-=delta
    g=np.vstack(((r.T@x).T+W/C,r.sum(axis=0)))
    return float(val),g.ravel()

def fit(x,y,w,pairs,N,K,C,lam):
    require(C>0 and lam>0 and K>1 and np.isfinite(x).all() and x.shape[0]==len(y)
            and set(y)==set(range(K)) and np.isclose(w.sum(),N),'training inputs')
    args=(x,y,w,pairs,N,K,C,lam)
    def solve(x0,limit):
        return minimize(objective,x0,args=args,jac=True,method='L-BFGS-B',
                        options=dict(maxiter=limit,ftol=1e-10))
    a=solve(np.zeros((x.shape[1]+1)*K),500)
    steps=int(a.nit)
    if not a.success and 'ITERATIONS' in str(a.message).upper():
        a=solve(a.x,2000)
        steps+=int(a.nit)
    if not (a.success and np.isfinite(a.x).all() and np.isfinite(a.fun) and np.isfinite(a.jac).all()):
        raise ArithmeticError('optimizer failure: '+str(a.message))
    return a.x.reshape(x.shape[1]+1,K),steps

def predict(x,mat):
    return softmax(x@mat[:-1]+mat[-1],axis=1)

def wf1(y,p):
    from sklearn.metrics import f1_score
    return float(f1_score(y,p.argmax(1),average='weighted',zero_division=0))

def choose(trials):
    valid=[t for t in trials if t.get('wf1') is not None and np.isfinite(t['wf1'])]
    require(len(trials)==len(GRID) and {(t['lambda'],t['C']) for t in trials}==set(GRID)
            and len(valid)*2>=len(GRID),'grid incomplete or majority failed')
    return min(valid,key=lambda t:(-t['wf1'],t['lambda'],t['C']))

def ranks(y,s,weights,ap=True):
    """Vectorized exact ties for ROC AUC and sklearn-style AP under case weights."""
    order=np.argsort(-s,kind='stable')
    cuts=np.r_[0,1+np.flatnonzero(np.diff(s[order]))]
    pos=np.add.reduceat(weights[:,order]*y[order],cuts,axis=1)
    neg=np.add.reduceat(weights[:,order]*(1-y[order]),cuts,axis=1)
    tp=np.cumsum(pos,axis=1)
    fp=np.cumsum(neg,axis=1)
    p=tp[:,-1]
    n=fp[:,-1]
    auc=np.divide(((tp-.5*pos)*neg).sum(1),p*n,out=np.full(len(p),np.nan),where=(p*n)>0)
    if not ap: return auc
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
    area=np.divide((pos*precision).sum(1),p,out=np.full(len(p),np.nan),where=p>0)
    return auc,area

def metrics(y,P,W):
    """P26 point definitions. Weighted F1 defined even if a rare class disappears."""
    K=P.shape[1]
    pred=np.argmax(P,axis=1)
    totals=W.sum(1)
    result=np.zeros((len(W),4))
    for k in range(K):
        a=(y==k).astype(float)
        b=(pred==k).astype(float)
        r=W@a
        h=W@b
        tp=W@(a*b)
        result[:,0]+=r*np.divide(2*tp,r+h,out=np.zeros_like(tp),where=(r+h)>0)
        result[:,1]+=np.divide(tp,r,out=np.full(len(r),np.nan),where=r>0)
        roc,ap=ranks(a,P[:,k],W)
        result[:,2]+=r*roc
        result[:,3]+=r*ap
    result[:,[0,2,3]]/=totals[:,None]
    result[:,1]/=K
    return result

def summarize(pt,draws,k):
    ok=np.isfinite(draws).all(axis=1)
    d=draws[ok,0]-draws[ok,1]
    row=dict(t4=float(pt[0]),baseline=float(pt[1]),delta=float(pt[0]-pt[1]),
             draws=int(len(draws)),valid=int(len(d)),undefined=int((~ok).sum()),
             lower_tail=int((d<=0).sum()),upper_tail=int((d>=0).sum()))
    if len(d)<.99*len(draws):
        row['interval_status']='insufficient valid draws'
        return row
    row['ci95']=np.quantile(d,[.025,.975]).tolist()
    row['p_two_sided']=float(min(1.,2*(1+min((d<=0).sum(),(d>=0).sum()))/(1+len(d))))
    if k:
        row['adjusted_ci']=np.quantile(d,[.025/k,1-.025/k]).tolist()
        row['family_size']=k
    return row

def weights(groups,B,seed=SEED):
    labels,inv=np.unique(groups,return_inverse=True)
    n=len(labels)
    require(n>1,'groups')
    gen=np.random.default_rng(seed)
    yield np.ones((1,len(inv)))
    for start in range(0,B,128):
        w=gen.multinomial(n,np.full(n,1/n),size=min(128,B-start)).astype(float)
        yield w[:,inv]

def bcn_eval(y,lesions,trial,ref,B=10000):
    y=np.asarray(y)
    require(set(y)==set(range(9)) and len(lesions)==len(y),'nine classes required')
    for p in (trial,ref):
        require(p.shape==(len(y),9) and np.isfinite(p).all() and np.all(p>=0)
                and np.allclose(p.sum(1),1.,rtol=0,atol=1e-5),'BCN probabilities')
    arr=np.concatenate([np.stack([metrics(y,p,w) for p in (trial,ref)],axis=1)
                        for w in weights(lesions,B)])
    return {k:summarize(arr[0,:,j],arr[1:,:,j],2 if j==0 else None) for j,k in enumerate(KEYS)}

def cbd_eval(folds,B=10000,expected=618):
    """Each fold has ID, y, T4 probability, CBDebug decision scores (n x 3).
    Treat the five fixed splits and three baseline seeds as fixed. Resample each
    unique image once globally per draw, retaining its cross-split dependence.
    """
    require(len(folds)==5,'five splits required')
    seen={}
    for ids,y,p,base in folds:
        require(len(set(ids))==len(ids)==len(y)==expected and set(y)=={0,1}
                and p.shape==(expected,) and base.shape==(expected,3)
                and np.isfinite(base).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),
                'incomplete CBDebug fold')
        for i,v in zip(ids,y):
            require(seen.setdefault(str(i),int(v))==v,'conflicting label across splits')
    result=[]
    for all_w in weights(np.concatenate([f[0] for f in folds]),B):
        per=[]
        for f,(_,y,p,base) in enumerate(folds):
            w=all_w[:,f*expected:(f+1)*expected]
            per.append(np.column_stack([ranks(y.astype(float),s,w,False) for s in [p,*base.T]]))
        result.append(np.stack(per,axis=1))
    scores=np.concatenate(result)
    m=scores.mean(axis=1)
    x=np.column_stack((m[:,0],m[:,1:].mean(axis=1)))
    row=summarize(x[0],x[1:],2)
    row['n_unique_images']=len(seen)
    row['per_split_t4_and_baseline_seeds']=scores[0].tolist()
    row['leave_one_split_out_delta']=[float(np.delete(scores[0,:,0]-scores[0,:,1:].mean(1),k).mean()) for k in range(5)]
    return row
