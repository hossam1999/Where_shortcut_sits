"""Descriptive, after the results: specificity of T4 at 90 and 95 percent sensitivity on unmodified images, from committed predictions (HIBA was computed the same way from A74). Run from the repository root."""
import pandas as pd,numpy as np
R="results/predictions/A84_combined_method/"; 
for f,n in (("part3_bcn20000","BCN"),("part3_pad_ufes_20","PAD"),("part3_ham10000","HAM")):
    d=pd.read_csv(R+f+".csv.gz",low_memory=False); k="fold" if "fold" in d else "split"; d=d[(d.model=="T4")&d.test_condition.astype(str).str.contains("unmodified")]; print(n,d.test_condition.unique().tolist(),d.train_condition.unique().tolist(),len(d),int(d.label.sum()))
    d=d.drop_duplicates([k,"image"]); G={g:i for i,g in enumerate(sorted(d.group.astype(str).unique()))}; P=[]
    for _,x in d.groupby(k): o=np.argsort(-x.score.values,kind="stable"); P.append((x.label.values[o],x.group.astype(str).map(G).values[o]))
    def sp(w,s):
        r=[]
        for y,g in P:
            W=w[g]; c=np.cumsum(W*y)/(W*y).sum(); i=np.searchsorted(c,s-1e-12); r.append(1-(W*(1-y))[:i+1].sum()/(W*(1-y)).sum())
        return np.mean(r)
    one=np.ones(len(G)); rng=np.random.default_rng(1)
    for s in (.9,.95):
        D=[sp(np.bincount(rng.integers(0,len(G),len(G)),minlength=len(G)).astype(float),s) for _ in range(2000)]; print("  sens",s,"spec",round(100*sp(one,s),1),np.round(100*np.percentile(D,[2.5,97.5]),1))
