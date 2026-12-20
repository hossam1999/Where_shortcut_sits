"""T4-LP: local comparisons learned from training triplets. NumPy only.
Inputs are post-T4 features. No data loader, file writes, fitting of T4 or network.
All statistics in fit_map must be fitted on a single training partition.
"""
import numpy as np

SEED=20261220
M=128
K=32
MODES=('plain','presence','location')

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def _matrix(x):
    x=np.asarray(x)
    need(x.ndim==2 and x.dtype.kind=='f' and min(x.shape)>0 and np.isfinite(x).all(),'finite floating matrix required')
    return x

def _unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-12)

def _shared_axis(a,b):
    # Two independent sets of distinct training groups, with random split fixed in advance.
    u,v=_unit(a),_unit(b)
    rho=np.clip((u*v).sum(1),0.,1.)
    return _unit(u+v),rho

def _average(x, inv, count):
    out=np.zeros((len(count),x.shape[1]),np.float64)
    np.add.at(out,inv,x)
    return out/count[:,None]

def _sq(x,c):
    return np.maximum((x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2.*(x@c.T),0.)

def _distances(x,s,mode):
    need(mode in MODES,'unknown ablation')
    c=s['center']
    d=_sq(x,c)
    for key in {'plain':(), 'presence':('presence',),'location':('presence','location')}[mode]:
        u=s[key]
        t=x@u.T-(c*u).sum(1)
        d-=s[key+'_rho']*t*t
    return np.maximum(d,0.)

def fit_map(x0,xin,xout,groups):
    """Only complete, correctly aligned training triplets, post-LEACE. One row per original.
    Pass effective lesion/duplicate group IDs. Within each group, average over photographs.
    No labels or inference-time artifacts are used to build neighborhoods.
    """
    x0,xin,xout=map(_matrix,(x0,xin,xout))
    need(x0.shape==xin.shape==xout.shape,'triplets misaligned')
    g=np.asarray(groups)
    need(g.shape==(len(x0),) and g.dtype.kind in 'iuU','groups must be nonmissing strings or integers')
    if g.dtype.kind=='U':
        need(all(t.strip().lower() not in ('','na','nan','null','none','<na>') for t in g),'missing group ID')
    elif np.any(g<0):
        raise ValueError('negative group ID')
    _,inv,count=np.unique(g,return_inverse=True,return_counts=True)
    need(len(count)>=max(M,K+1),'too few distinct training groups')
    clean=_average(x0,inv,count)
    xi=_average(xin,inv,count)
    xo=_average(xout,inv,count)
    presence=(xi+xo)*.5-clean
    position=(xi-xo)*.5
    del xi,xo
    rng=np.random.default_rng(SEED)
    seeds=rng.choice(len(clean),size=M,replace=False)
    d=_sq(clean[seeds],clean)
    d[np.arange(M),seeds]=np.inf
    neighbors=np.argsort(d,axis=1,kind='stable')[:,:K]
    for row in neighbors:
        rng.shuffle(row)
    def means(a,ids):
        return np.stack([a[i].mean(0) for i in ids])
    center=means(clean,neighbors)
    halves=np.split(neighbors,2,axis=1)
    u,r=_shared_axis(*(means(presence,ids) for ids in halves))
    def orthogonal(v):
        return v-(v*u).sum(1,keepdims=True)*u
    v,t=_shared_axis(*(orthogonal(means(position,ids)) for ids in halves))
    v=_unit(orthogonal(v))
    need(np.max(np.abs((u*v).sum(1)))<1e-7,'invalid axes')
    s=dict(center=center,presence=u,location=v,presence_rho=r,location_rho=t)
    # Bandwidth and scale are shared across the three maps. Each lesion has one vote.
    dist=_sq(clean,center)
    scale=np.median(dist,axis=0)/3.
    need(scale.min()>1e-12,'degenerate population')
    raw=np.exp(-dist/scale)
    s.update(scale=scale,mu=raw.mean(0),sd=raw.std(0).clip(min=1e-6))
    return s

def validate_state(s):
    c=_matrix(s['center'])
    need(len(c)==M,'wrong landmark count')
    for k in ('presence','location'):
        a=_matrix(s[k])
        need(a.shape==c.shape and np.max(np.linalg.norm(a,axis=1))<=1+1e-7,'bad axis')
        r=np.asarray(s[k+'_rho'])
        need(r.shape==(M,) and np.all((0<=r)&(r<=1)),'bad reliability')
    need(np.max(np.abs((s['presence']*s['location']).sum(1)))<1e-7,'nonorthogonal axes')
    for k in ('scale','sd','mu'):
        a=np.asarray(s[k])
        need(a.shape==(M,) and np.isfinite(a).all() and (a>0).all(),'bad map statistics')

def block(x,s,mode='location',batch=512):
    """M additional columns. At inference, x is a clean whole-image feature matrix."""
    validate_state(s)
    x=_matrix(x)
    need(x.shape[1]==s['center'].shape[1] and batch>0,'wrong dimensions')
    result=np.empty((len(x),M))
    for j in range(0,len(x),batch):
        xb=np.asarray(x[j:j+batch],np.float64)
        d=_distances(xb,s,mode)
        z=(np.exp(-d/s['scale'])-s['mu'])/s['sd']
        result[j:j+len(xb)]=_unit(z)
    need(np.isfinite(result).all(),'nonfinite features')
    return result

def extend(x,s,mode='location'):
    """Append one block. Keep the original T4 blocks unchanged."""
    return np.column_stack((x,block(x,s,mode)))

def fit_from_t4(x,pairs,n,groups):
    """For bench.prepare ordering. x contains N clean rows, inside rows, outside rows."""
    x=_matrix(x)
    p=np.asarray(pairs)
    need(p.ndim==2 and p.shape[1]==3 and p.dtype.kind in 'iu' and len(p)>0,'bad pairs')
    a,i,o=p.T
    need(len(groups)==n and len(x)==n+2*len(p) and np.all((a>=0)&(a<n)) and
         len(np.unique(a))==len(a) and np.all(a[1:]>a[:-1]) and
         np.array_equal(i,np.arange(n,n+len(a))) and np.array_equal(o,i+len(a)),'T4 layout mismatch')
    return fit_map(x[a],x[i],x[o],np.asarray(groups)[a])
