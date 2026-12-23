"""Post hoc (*), after A79 and A81 were known: interaction of the masked classifier (M0) minus that of the whole-image classifier (N0) with natural hair, from the committed predictions.
10,000 draws of lesion groups, 95 % intervals, mean of five folds. Nothing is fitted.   python excess.py > results.txt"""
import pandas as pd,numpy as np
from multiprocessing import Pool
from pathlib import Path
P=str(Path(__file__).resolve().parents[4]/"results/predictions")+"/"; B=10000
F={"PanDerm-L":(P+"A79_hair_location/main_design.csv.gz","M0","N0"),"DermLIP":(P+"A81_encoder_location/hair/DL.csv.gz","DermLIP PanDerm-B, M0","DermLIP PanDerm-B, N0"),"DINOv2":(P+"A81_encoder_location/hair/DINO.csv.gz","DINOv2-L, M0","DINOv2-L, N0")}
def auc(y,x,w):
    o=np.argsort(x,kind="mergesort"); x,y,w=x[o],y[o],w[:,o]; cp=np.cumsum(w*y,1); cq=np.cumsum(w*(1-y),1); a=np.r_[0,np.flatnonzero(np.diff(x))+1]; b=np.r_[a[1:],len(x)]-1
    lp,lq=(np.where(a>0,c[:,a-1],0) for c in(cp,cq)); return ((cp[:,b]-lp)*(lq+cq[:,b])/2).sum(1)/(cp[:,-1]*cq[:,-1])
def job(n):
    f,M,N=F[n]; d=pd.read_csv(f); d=d[d.model.isin([M,N])]; k="fold" if "fold" in d else "split"; tr=sorted(d.train_condition.unique()); te=[t for t in d.test_condition.unique() if "reversed" in t]; d=d[d.test_condition.isin(te)]
    G=np.sort(d.group.unique()); at=pd.Series(range(len(G)),index=G); A={}; cnt=2500; out=[]
    for part in range(5):
        rng=np.random.default_rng([20261226,part]); W=rng.multinomial(len(G),np.ones(len(G))/len(G),size=B//4 if part else 1).astype(np.float32); W=np.ones((1,len(G)),np.float32) if part==0 else W; a={}
        for (m,t,e),g in d.groupby(["model","train_condition","test_condition"]): a[m,"in" if "inside" in t else "out","in" if "inside" in e else "out"]=np.mean([auc(q.label.to_numpy(float),q.score.to_numpy(),W[:,at[q.group].to_numpy()].astype(float)) for _,q in g.groupby(k)],0)
        I=lambda m:(a[m,"in","out"]-a[m,"in","in"])-(a[m,"out","out"]-a[m,"out","in"]); out.append(np.stack([I(M),I(N),I(M)-I(N)]))
    b=np.concatenate(out[1:],1); r=[]
    for i,q in enumerate(("I mask","I whole","I mask - I whole")): z=np.quantile(b[i],[.025,.975]); r.append(f"{n:10s}{q:18s}{out[0][i][0]:.4f} [{z[0]:.4f}, {z[1]:.4f}] valid {np.isfinite(b[i]).sum()}")
    return "\n".join(r)
if __name__=="__main__":
    with Pool(3) as p: print("\n".join(p.map(job,F)))
