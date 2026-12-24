"""Descriptive, after the results: T1 - N0 (balanced disc copies) on the ISIC 2019 trap sets, bias 1, five splits, lesion-group bootstrap, from the committed A77 predictions. Run from the repository root. N1 - N0 is the check against A77."""
import pandas as pd,numpy as np,json
d=pd.read_csv("results/predictions/A77_natural19/isic2019_traps.csv.gz",low_memory=False)
print(list(d.columns)); print(d.groupby(["model","train_condition","test_condition"]).split.nunique().to_string()[:2500])
d=d[d.model.isin(["T1","N0","N1"])]; 
c=[x for x in d.test_condition.unique() if "reversed" in str(x) or "bias" in str(x)]; print(c)
q=d[d.train_condition.astype(str).str.contains("bias 1")&d.split.isin([1,2,3,4,5])]
q=q[q.test_condition.astype(str).str.contains("reversed|bias 1")]; print(q.test_condition.unique(),q.train_condition.unique(),len(q))
G={g:i for i,g in enumerate(sorted(q.group.astype(str).unique()))}; ng=len(G)
def prep(x):
    o=np.argsort(x.score.values,kind="stable"); s=x.score.values[o]; return s,x.label.values[o].astype(int),np.array([G[str(g)] for g in x.group.values[o]])
P={(m,k):prep(q[(q.model==m)&(q.split==k)]) for m in("T1","N0","N1") for k in range(1,6)}
E={k:np.r_[0,np.flatnonzero(np.diff(v[0]))+1] for k,v in P.items()}
def auc(k,w):
    s,y,g=P[k]; W=w[g]; p=np.add.reduceat(W*y,E[k]); n=np.add.reduceat(W*(1-y),E[k]); c=np.cumsum(n)-n; return (p*(c+.5*n)).sum()/(p.sum()*n.sum())
one=np.ones(ng); M=lambda m,w:np.mean([auc((m,k),w) for k in range(1,6)])
print({m:round(M(m,one),4) for m in("T1","N0","N1")}); rng=np.random.default_rng(20261224); D=[]
for _ in range(10000):
    w=np.bincount(rng.integers(0,ng,ng),minlength=ng).astype(float); a=M("N0",w); D.append((M("T1",w)-a,M("N1",w)-a))
D=np.array(D); r={"T1-N0":[M("T1",one)-M("N0",one),*np.percentile(D[:,0],[2.5,97.5])],"N1-N0":[M("N1",one)-M("N0",one),*np.percentile(D[:,1],[2.5,97.5])]}; print(r); json.dump(r,open("results/extensions/copies_isic2019.json","w"))
