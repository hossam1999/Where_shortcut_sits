"""V15 paired multiscale probe. No downloads, dataset reads, fitting or scoring on import.
PIL geometry and a SciPy CPU reference. The GPU hooks use the existing thesis environment.
"""
import math
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def _grid(w,h,long_edge):
    # Keep the full field, nearest 16-pixel multiple for the shorter side.
    def side(v):
        return max(16,16*int(math.floor(long_edge*v/max(w,h)/16+.5)))
    return side(w),side(h)


def _window(mask, fallback):
    h,w=mask.shape
    if fallback or not mask.any() or mask.all():
        return (0,0,w,h),False
    ys,xs=np.nonzero(mask)
    x,y=int(xs.min()),int(ys.min())
    u,v=int(xs.max())+1,int(ys.max())+1
    side=int(math.ceil(1.5*max(u-x,v-y)))
    # Clip dimensions, shifting the window before shortening it at a border.
    s,t=min(side,w),min(side,h)
    x0=max(0,min(w-s,(x+u-s)//2))
    y0=max(0,min(h-t,(y+v-t)//2))
    return (x0,y0,x0+s,y0+t),True


def _outside_blur(img,mask):
    # Preserve source lesion pixels and a small halo exactly. Blend over a second halo.
    if not mask.any() or mask.all():
        return img.copy()
    rgb=np.asarray(img,dtype=np.float32)
    r=max(1.,.02*min(mask.shape))
    a=np.clip((distance_transform_edt(~mask)-r)/r,0,1)
    a=(a*a*(3-2*a)).astype(np.float32)[...,None]
    lo=gaussian_filter(rgb,sigma=(r/2,r/2,0),mode='reflect')
    return Image.fromarray(np.rint(rgb*(1-a)+lo*a).clip(0,255).astype(np.uint8))


def make_views(image,mask,fallback=False,training=False):
    """Return PIL RGB views plus geometry. Input must be aligned in native E7 pixels."""
    im=image.convert("RGB")
    m=np.asarray(mask)
    if m.shape!=(im.height,im.width) or not np.isfinite(m).all() or not np.isin(m,[0,1,255]).all():
        raise ValueError("An aligned binary mask is required")
    m=m.astype(bool)
    box,valid=_window(m,fallback)
    def build(pic):
        crop=pic.crop(box)
        return (pic.resize(_grid(*pic.size,400),Image.Resampling.BILINEAR),
                crop.resize(_grid(*crop.size,224),Image.Resampling.BILINEAR))
    f,z=build(im)
    views={'F':f,'Z':z}
    if training:
        views['Fb'],views['Zb']=build(_outside_blur(im,m) if valid else im)
    return views,dict(box=box,valid=valid,area=float(m.mean()))


def encode_batch(model,images):
    """Supply same-size views, grouped by geometry. Run inside the pinned DermFM-Zero fork."""
    import torch
    if not images or len({im.size for im in images})!=1:
        raise ValueError("Nonempty shape-homogeneous batch required")
    if model.training or not model.visual.use_prehead_features or model.visual.l2_normalize:
        raise ValueError("Require eval mode and unnormalized Open pre-head features")
    a=np.stack([np.asarray(im.convert('RGB'),np.float32) for im in images])
    if a.shape[1]%16 or a.shape[2]%16:
        raise ValueError("Invalid patch grid")
    x=torch.from_numpy(a).permute(0,3,1,2).contiguous().to(next(model.parameters()).device)
    with torch.inference_mode():
        h,t=model.visual((x/255.-.5)/.5)
        if h.shape!=(len(a),1024) or t.shape!=(len(a),a.shape[1]*a.shape[2]//256,1024):
            raise ValueError("Unexpected Open feature shapes")
        out=h.float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite features")
    return out


def verify_keys(keys,*others):
    keys=list(keys)
    if not keys or len(set(keys))!=len(keys) or any(list(x)!=keys for x in others):
        raise ValueError("Mismatched or duplicate image keys")


def _parts(data, gamma, paired):
    if not np.isfinite(gamma) or gamma<=0:
        raise ValueError('Require positive gamma')
    names=['G','L','F','Z']
    x=[np.asarray(data[n],dtype=np.float64) for n in names]
    alt=x[:2]+[np.asarray(data[n],dtype=np.float64) for n in ['Fb','Zb']] if paired else []
    if any(a.ndim!=2 or len(a)!=len(x[0]) or min(a.shape)<1 or not np.isfinite(a).all() for a in x+alt):
        raise ValueError("Invalid feature blocks")
    if any(a.shape!=b.shape for a,b in zip(x,alt)):
        raise ValueError("Nonmatching pair shapes")
    return x,alt,[1.,1.,gamma/math.sqrt(2),gamma/math.sqrt(2)]


def fit_repo(BlockProbe, data, y, C, gamma, paired=True, device='cuda'):
    """Use scripts/replication/v11/probe.py BlockProbe in the thesis environment."""
    x,alt,w=_parts(data,gamma,paired)
    m=BlockProbe(w,C=C,strength=1. if paired else 0.,device=device)
    m.fit(x,np.asarray(y),paired_views=[(alt,None)] if paired else ())
    if not m.converged:
        raise RuntimeError(m.message)
    return m


def predict_repo(model,data):
    return model.predict_proba([data[n] for n in ('G','L','F','Z')])


def _transform(blocks,stats,weights):
    out=[]
    for b,(mu,sd),weight in zip(blocks,stats,weights):
        z=(b-mu)/sd
        out.append(weight*z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-12))
    return np.concatenate(out,axis=1)


def objective(v,x,y,k,C,d):
    a=v.reshape(x.shape[1]+1,k)
    W,b=a[:-1],a[-1]
    z=x@W+b
    rows=np.arange(len(x))
    value=(logsumexp(z,axis=1)-z[rows,y]).sum()+(W*W).sum()/(2*C)
    err=softmax(z,axis=1)
    err[rows,y]-=1
    dw=x.T@err+W/C
    if d is not None:
        change=d@W
        change-=change.mean(axis=1,keepdims=True)
        value+=(change**2).sum()/(2*k)
        dw+=d.T@change/k
    return value,np.vstack([dw,err.sum(0)]).ravel()


def fit_cpu(data,y,C,gamma,paired=True):
    """For small reference checks, using training rows only."""
    x,alt,w=_parts(data,gamma,paired)
    y=np.asarray(y)
    k=len(np.unique(y))
    if not np.isfinite(C) or C<=0 or k<2 or y.shape!=(len(x[0]),) or y.dtype.kind not in 'iu' or not np.array_equal(np.unique(y),np.arange(k)):
        raise ValueError("Invalid C or labels")
    st=[(a.mean(0),np.maximum(a.std(0),1.e-6)) for a in x]
    a=_transform(x,st,w)
    d=_transform(alt,st,w)-a if paired else None
    opt=minimize(objective,np.zeros((a.shape[1]+1)*k),args=(a,y,k,C,d),jac=True,method='L-BFGS-B',options=dict(ftol=1e-10,maxiter=500))
    if not opt.success:
        raise RuntimeError(opt.message)
    return st,gamma,opt.x.reshape(-1,k)


def predict_cpu(model,data):
    stats,gamma,beta=model
    x,_,w=_parts(data,gamma,False)
    return softmax(_transform(x,stats,w)@beta[:-1]+beta[-1],axis=1)
