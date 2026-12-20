"""MILK10k local export helpers. No networking. No IDs or probabilities included."""
import numpy as np
import csv,io
LABELS=('AKIEC','BCC','BEN_OTH','BKL','DF','INF','MAL_OTH','MEL','NV','SCCKA','VASC')
HEADER=('lesion',)+LABELS

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def _probs(p,n):
    a=np.asarray(p,float)
    require(a.shape==(n,len(LABELS)) and np.isfinite(a).all() and np.all((a>=0)&(a<=1)), 'probabilities')
    return a

def lesion_order(metadata_rows):
    groups={}
    ids=set()
    for row in metadata_rows:
        ident=row['isic_id']
        lesion=row['lesion_id']
        require(ident.strip() and lesion.strip() and ident not in ids, 'missing/duplicate ID')
        ids.add(ident)
        groups.setdefault(lesion,[]).append(row['image_type'])
    require(len(groups)==479 and len(ids)==958 and all(sorted(v)==['clinical: close-up','dermoscopic'] for v in groups.values()),'wrong pairs')
    return tuple(groups)

def submission(metadata_rows, lesion_ids, probabilities, class_names):
    order=lesion_order(metadata_rows)
    require(tuple(class_names)==LABELS and len(lesion_ids)==len(order) and set(lesion_ids)==set(order),'ID/class mismatch')
    p=_probs(probabilities,len(order))
    require(np.allclose(p.sum(1),1,rtol=0,atol=1e-6),'expected softmax output')
    table=dict(zip(lesion_ids,p))
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(HEADER)
    for lesion in order:
        w.writerow([lesion]+[format(v,'.17g') for v in table[lesion]])
    return buf.getvalue()

def macro_f1(y,p):
    """For labelled development cases only. ISIC threshold applied independently."""
    y=np.asarray(y)
    require(y.ndim==1 and y.dtype.kind in 'iu' and set(y)==set(range(len(LABELS))), 'use full pooled OOF labels')
    truth=y[:,None]==np.arange(len(LABELS))
    pred=_probs(p,len(y))>=0.5
    values=2*(truth&pred).sum(0)/(truth.sum(0)+pred.sum(0))
    return float(values.mean()),values

def apply_temperature(p,t):
    a=_probs(p,len(p))
    require(t>0 and np.allclose(a.sum(1),1,rtol=0,atol=1e-6),'softmax inputs')
    if t==1.: return a.copy()
    b=a**(1./t)
    return b/b.sum(1,keepdims=True)

def choose_temperature(y,p):
    """Development OOF only. Fixed global grid, tie to largest T. No per-class search."""
    grid=(1.,.75,.5,1./3.)
    values=[macro_f1(y,apply_temperature(p,t))[0] for t in grid]
    return grid[int(np.argmax(values))],values
