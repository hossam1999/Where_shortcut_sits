"""Descriptive, after the results: mask against whole image when the disc changed position (BCN20000, PAD-UFES-20), from the committed A86 predictions. Run from the repository root."""
import pandas as pd,numpy as np,json
R="results/predictions/A86_matched_whole/"; out={}
def prep(x,G): o=np.argsort(x.score.values,kind="stable"); s=x.score.values[o]; return x.label.values[o].astype(float),x.group.astype(str).map(G).values[o],np.r_[0,np.flatnonzero(np.diff(s))+1]
def auc(p,w): y,g,e=p; W=w[g]; a=np.add.reduceat(W*y,e); n=np.add.reduceat(W*(1-y),e); return (a*(np.cumsum(n)-.5*n)*1).sum()/(a.sum()*n.sum()) if False else (a*((np.cumsum(n)-n)+.5*n)).sum()/(a.sum()*n.sum())
for f,n in (("bcn20000","BCN"),("pad_ufes_20","PAD")):
    d=pd.read_csv(R+f+".csv.gz",low_memory=False); d=d[d.model.isin(["A1-in","A1-out","B1-in","B1-out"])&d.test_condition.isin(["disc inside","disc outside"])]
    d["group"]=d.split.astype(str)+"|"+d.group.astype(str); K=sorted(d.split.unique()); G={g:i for i,g in enumerate(sorted(d.group.unique()))}; sp=np.array([g.split("|")[0] for g in sorted(G)])
    P={(m,t,k):prep(x,G) for (m,t,k),x in d.groupby(["model","test_condition","split"])}; M=lambda m,t,w:np.mean([auc(P[(m,t,k)],w) for k in K]); one=np.ones(len(G)); rng=np.random.default_rng(20261224); idx=[np.flatnonzero(sp==str(k)) for k in K]
    C={(a,t):[] for a in("in","out") for t in("disc inside","disc outside")}
    for _ in range(3000):
        w=np.zeros(len(G)); 
        for ix in idx: w[ix]=np.bincount(rng.integers(0,len(ix),len(ix)),minlength=len(ix))
        for a,t in C: C[(a,t)].append(M(f"A1-{a}",t,w)-M(f"B1-{a}",t,w))
    for (a,t),v in C.items():
        r=[M(f"A1-{a}",t,one),M(f"B1-{a}",t,one)]; out[f"{n}|{a}|{t}"]=r+[r[0]-r[1],*np.percentile(v,[2.5,97.5])]; print(n,"trained",a,"test",t,[round(float(z),3) for z in out[f"{n}|{a}|{t}"]],flush=True)
json.dump({k:[float(z) for z in v] for k,v in out.items()},open("results/extensions/changed_position.json","w"))
