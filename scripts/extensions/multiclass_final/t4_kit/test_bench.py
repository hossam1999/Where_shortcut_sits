import unittest, tempfile
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from types import SimpleNamespace
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
import bench as B
import adapters as A
try:
    import core
except ModuleNotFoundError:
    core=None

class Test(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(14)

    def test_gradient(self):
        for K in [2,9]:
            n=3*K
            labels=np.arange(n)%K
            orig,w,pairs=B.prepare(labels,labels!=1)
            x=self.r.normal(size=(len(w),4))
            p=self.r.normal(size=5*K)
            args=(x,labels[orig],w,pairs,n,K,3.,.1)
            _,g=B.objective(p,*args)
            for a,v in enumerate(np.eye(len(p))*1e-5):
                fd=(B.objective(p+v,*args)[0]-B.objective(p-v,*args)[0])/2e-5
                self.assertAlmostEqual(fd,g[a],places=6)

    @unittest.skipIf(core is None,'put A8 directory on PYTHONPATH')
    def test_exact_binary(self):
        n=10
        y=np.arange(n)%2
        ix,w,pairs=B.prepare(y,np.ones(n,bool))
        x=self.r.normal(size=(3*n,6))
        p=self.r.normal(size=14)
        val,g=core.PairHead(3.,.1).objective(p,x,y[ix],w,pairs,n)
        loss,grad=B.objective(p,x,y[ix],w,pairs,n,2,3.,.1)
        np.testing.assert_allclose([val],[loss/n],rtol=1e-12)
        np.testing.assert_allclose(g,grad/n,atol=1e-12)

    @unittest.skipIf(core is None,'put A8 directory on PYTHONPATH')
    def test_leace(self):
        x=self.r.normal(size=(80,9))
        y=np.arange(len(x))%9
        a=self.r.integers(0,2,size=(len(x),3))
        s=A.leace_state(x,y,a)
        q=self.r.normal(size=(13,9))
        out=q-((q-s['mu'])@s['L'])@s['R']
        np.testing.assert_allclose(core.leace_dxd(x,y,a)(q),out,atol=1e-11)

    def test_wf_metrics(self):
        y=np.tile(np.arange(9),12)
        p=self.r.integers(1,4,(len(y),9)).astype(float)
        p/=p.sum(1)[:,None]
        w=self.r.integers(0,5,(5,len(y)))
        for wi,got in zip(w,B.metrics(y,p,w)):
            j=np.repeat(np.arange(len(y)),wi)
            yy=y[j]; pp=p[j]; z=pp.argmax(1); Y=np.eye(9)[yy]
            want=[f1_score(yy,z,average='weighted'),balanced_accuracy_score(yy,z),
                  roc_auc_score(Y,pp,average='weighted'),average_precision_score(Y,pp,average='weighted')]
            np.testing.assert_allclose(want,got,atol=1e-12)

    def test_singletons(self):
        y=np.array([0,1,2,1])
        o,w,t=B.prepare(y,np.array([True,True,False,True]))
        np.testing.assert_allclose(np.bincount(o,weights=w),1.)
        self.assertTrue((o[t]==t[:,:1]).all())
        self.assertFalse(2 in t)
        self.assertEqual(y[2],2)

    def test_paired_boot(self):
        ids=np.asarray([str(i) for i in range(60)])
        y=np.arange(60)%2
        p=self.r.random(60)
        b=np.column_stack((p,p,p))
        item=(ids,y,p,b)
        out=B.cbd_eval([item]*5,150,60)
        self.assertEqual(out['n_unique_images'],60)
        np.testing.assert_allclose(out['adjusted_ci'],0.,atol=1e-12)
        self.assertAlmostEqual(out['t4'],roc_auc_score(y,p))
        with self.assertRaises(ValueError): B.cbd_eval([item]*4+[(ids,1-y,p,b)],150,60)
        with self.assertRaises(ValueError): B.cbd_eval([item]*5,150)

    def test_groups(self):
        d=next(iter(list(B.weights(np.array(['a','b','a','b','c']),50))[1:]))
        np.testing.assert_array_equal(d[:,0],d[:,2])
        np.testing.assert_array_equal(d[:,1],d[:,3])
        row=B.summarize([.8,.6],np.array([[.8,.6],[np.nan,.1]]),2)
        self.assertNotIn('adjusted_ci',row)

    def test_grid(self):
        r=[{'C':c,'lambda':l,'wf1':.4} for l,c in B.GRID]
        self.assertEqual(B.choose(r),(r[0]))
        for t in r[:4]: t['wf1']=None
        with self.assertRaises(ValueError): B.choose(r)

    def test_alignment(self):
        d=pd.DataFrame({'image':['b.png','a.png'],'score':[1,2]})
        self.assertEqual(A.align(d,['a','b']).score.tolist(),[2,1])
        with self.assertRaises(ValueError): A.align(d,['a','c'])
        with self.assertRaises(ValueError): A.norm_ids(np.array(['a','a.png']))

    def test_cbd_full_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=root/'results/replication/cbdebug'
            base.mkdir(parents=True)
            ids=np.asarray(['I'+str(i) for i in range(618)])
            y=np.arange(618)%2
            p=self.r.random(618)
            v=np.arange(565)
            prior=pd.DataFrame(dict(image=ids[v],label=y[v],p1=p[v],arm='T4',test='clean',position='clean',split='split1'))
            prior.to_csv(root/'a8_p3_predictions_cbd.csv.gz',index=False)
            frames=[pd.DataFrame(dict(image=[i+'.png' for i in ids],seed=sd,method='CBDebug',split=1,
                                      label=y,score=p)) for sd in range(1,4)]
            pd.concat(frames).sample(frac=1,random_state=1).to_csv(base/'cbdebug_scores.csv.gz',index=False)
            st=SimpleNamespace(_w=lambda name,j:p[[int(i[1:]) for i in j]])
            raw=dict(y=y,split='split1',te=v,ids=ids,clean=lambda j:p[j])
            item=(1,raw,{},ids,y)
            a=A.cbd_fold(item,root,st,None,root,restore=lambda k:lambda x:x)
            np.testing.assert_allclose(a[2],p)
            np.testing.assert_allclose(a[3][:,0],p)
            with self.assertRaises(ValueError): A.cbd_fold(item,root,st,None,root,restore=lambda k:lambda x:1-x)

    @unittest.skipIf(core is None,'put A8 directory on PYTHONPATH')
    def test_bcn_end_to_end(self):
        r=self.r
        n=126
        y=np.arange(n)%9
        ids=np.arange(n).astype(str)
        d=pd.DataFrame(dict(image=ids,lesion_id=ids,label=y))
        idx=dict(train=np.arange(90),val=np.arange(90,108),test=np.arange(108,126))
        good=np.ones(n,bool); good[::7]=False
        common=SimpleNamespace(flags=lambda d:(np.zeros((len(d),3)),np.zeros(len(d),bool)),eligible=lambda a,y:[0])
        f={k:[r.normal(size=(n,4)) for _ in range(4)] for k in ['bcn','bcnloc_inside','bcnloc_outside']}
        calls=[]
        def get(nm,key):
            j=np.asarray(key,int)
            calls.append(j)
            return [v[j] for v in f[nm]]
        stage=SimpleNamespace(_w=get)
        m=d,idx,good
        c,t,s=A.develop_bcn(m,common,stage,core,lambda:None,lambda t,x:None)
        self.assertFalse(any((i>=108).any() for i in calls))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            dest=root/'results/replication/panderm/lp'
            dest.mkdir(parents=True)
            z=pd.DataFrame(dict(filename=ids[108:],true_label=y[108:]))
            # Use file-like names, just as in P26.
            for k in range(9): z['probability_class_'+str(k)]=1/9
            z.to_csv(dest/'bcn20000.csv',index=False)
            np.savez(root/'saved.npz',**s)
            with np.load(root/'saved.npz',allow_pickle=False) as restored:
                names,yy,lesions,trial,base=A.bcn_score(m,root,stage,core,restored)
            np.testing.assert_allclose(trial.sum(1),1)
            self.assertEqual(trial.shape,(18,9))
            self.assertEqual(len(t),6)
            with self.assertRaises(ValueError): A.bcn_summary((names,yy,lesions,trial,base),50)

if __name__=='__main__': unittest.main()
