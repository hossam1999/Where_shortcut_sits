"""Run only with the audited original offline t4kit bench.py importable. Synthetic inputs."""
import numpy as np
import local_map as m

def main():
    import bench as B
    rng=np.random.default_rng(30)
    for k in (9,11):
        n=k*20
        y=np.arange(n)%k
        X=rng.normal(size=(n,36))
        g=np.arange(n)
        orig,w,pairs=B.prepare(y,g%10!=0)
        x=X[orig]+rng.normal(size=(len(orig),36))*.03
        state=m.fit_from_t4(x,pairs,n,g)
        for mode in m.MODES:
            a=m.extend(x,state,mode)
            mat,it=B.fit(a,y[orig],w,pairs,n,k,3,.01)
            unseen=rng.normal(size=(5,36))
            probs=B.predict(m.extend(unseen,state,mode),mat)
            if probs.shape!=(5,k) or not np.allclose(probs.sum(1),1): raise ValueError('bad prediction')
            print('synthetic',k,mode,'iterations',it)
if __name__=='__main__': main()
