import unittest
import numpy as np
from scipy.optimize import check_grad
import core
import x3_head as h
import x3_eval as e


class Fit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.y = np.tile(np.arange(36)%4==0,3).astype(int)
        self.o = np.tile(np.arange(36),3)
        self.v = np.repeat([0,1,2],36)
        self.x = rng.normal(size=(108,7))
        self.B = [self.x[:,:3],self.x[:,3:]]
        self.pairs = h.check_triplets(self.y,self.o,self.v)
        self.p = rng.normal(size=16)*.2

    def test_gradients(self):
        for mode in ('X3','balanced'):
            m=h.Head(3.,.1,mode)
            def f(p): return m.objective(p,self.x,self.y,None,self.pairs,36)
            self.assertLess(check_grad(lambda p:f(p)[0],lambda p:f(p)[1],self.p),2e-6)

    def test_equal_loss(self):
        v=[h.loss_grad(np.zeros(108),self.y,self.pairs,1.,m) for m in ('X3','balanced')]
        self.assertAlmostEqual(v[0][0],np.log(2))
        np.testing.assert_allclose(v[0][2],v[1][2])
        self.assertAlmostEqual(v[0][2][self.y==0].sum(),.25)
        self.assertAlmostEqual(v[0][2][self.y==1].sum(),-.25)

    def test_t4_exact_balanced_limit(self):
        y=np.tile(np.arange(36)%2,3)
        args=(self.p,self.x,y,np.full(108,1./3),self.pairs,36)
        a=core.PairHead(3.,.1).objective(*args)
        b=h.Head(3.,.1,'balanced').objective(*args)
        self.assertAlmostEqual(a[0],b[0],places=12)
        np.testing.assert_allclose(a[1],b[1],atol=1e-12)

    def test_tilt_direction_and_symmetry(self):
        m=np.zeros(108)
        m[self.pairs[0,1]]=-3
        a=h.loss_grad(m,self.y,self.pairs,.1,'X3')
        b=h.loss_grad(m,self.y,self.pairs,.1,'balanced')
        c=h.loss_grad(m,self.y,self.pairs[:,[0,2,1]],.1,'X3')
        self.assertGreater(a[0],b[0])
        self.assertGreater(abs(a[2][36]),abs(b[2][36]))
        np.testing.assert_allclose(a[2],c[2])

    def test_extremes(self):
        z=h.loss_grad(np.linspace(-1e4,1e4,108),self.y,self.pairs,.1,'X3')
        self.assertTrue(np.isfinite(np.r_[z[0],z[1],z[2]]).all())

    def test_conflicting_labels(self):
        y=self.y.copy()
        y[-1]=1-y[-1]
        with self.assertRaises(ValueError):
            h.Head(1,.1).fit(self.B,y,self.o,self.v)

    def test_duplicate(self):
        self.v[0]=1
        with self.assertRaises(ValueError):
            h.Head(1,.1).fit(self.B,self.y,self.o,self.v)

    def test_prior_threshold(self):
        p=h.training_prior_adjust([.0,.24,.25,.26,1],self.y[:36])
        self.assertAlmostEqual(p[2],.5)
        self.assertTrue((np.diff(p)>0).all())

    def test_fitted(self):
        trip=(self.B,self.y,self.o,self.v,np.array([self.v>0]).T)
        f=core.leace_dxd(self.x,self.y,trip[-1].astype(float))
        tf=lambda b:np.split(f(np.column_stack(b)),[3],axis=1)
        t4=core.PairHead(3.,.1).fit(tf(self.B),self.y,self.o,self.v)
        m=h.fit_on_t4({'trip':trip},tf,t4,{'status':'ok','C':3.,'lambda':.1})
        p=m.predict_proba(tf(self.B))
        np.testing.assert_allclose(p.sum(1),1.)
        np.testing.assert_allclose(p[:6],m.predict_proba(tf([b[:6] for b in self.B])))
        with self.assertRaises(ValueError):
            h.fit_on_t4({'trip':trip},tf,t4,{'status':'ok','C':1.,'lambda':.1})


class Ev:
    def has(self,key): return True
    def pt(self,key,metric):
        arm,side,_=key
        return (.8 if metric=='auroc' else .7+dict(X3=.04,balanced=.02,T4=0,**{'T4-prior':.01})[arm]) + (.01 if side=='inside' else 0.)
    def d(self,key,metric):
        return np.full(10000,self.pt(key,metric))


class Gate(unittest.TestCase):
    def setUp(self):
        self.r=[r for ep in e.ALL for r in e.paired(Ev(),ep)]

    def test_pass(self):
        self.assertEqual(e.decide(self.r),'criterion met')
        self.assertEqual(sum(r['k']==6 for r in self.r),6)
        self.assertAlmostEqual(self.r[0]['candidate'],.74)

    def test_missing(self):
        self.assertEqual(e.decide(self.r[:-1]),'unresolved')

    def test_guard(self):
        self.r[3]['delta']=-.012
        self.assertEqual(e.decide(self.r),'safeguard failed')

    def test_component(self):
        for r in self.r:
            if r['ref']=='balanced':
                r['lo']=-.002
        self.assertEqual(e.decide(self.r),'incremental effect not established')

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            e.decide(self.r + self.r[:1])


if __name__=='__main__':
    unittest.main()
