import unittest
import numpy as np
from scipy.special import softmax
import v16 as v
from compare_v16 import compare, verdict, CORE, PROTOCOLS


class Check(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(16)
        self.pat=np.repeat(np.arange(12),6)
        self.les=np.tile([0,0,1,2,2,2],12)
        self.y=(self.les+self.pat)%3
        self.g=self.rng.normal(size=(72,5))
        self.l=self.rng.normal(size=(72,4))
        self.rel=v.Relations(self.y,self.les,self.pat)

    def test_counts(self):
        self.assertEqual((self.rel.repeated,self.rel.informative,len(self.rel.i)),(24,12,36))
        self.assertAlmostEqual(self.rel.mass.sum(),1)
        self.assertAlmostEqual(self.rel.weights.sum(),1)

    def test_derivative(self):
        w=self.rng.normal(size=18)
        fn=lambda vec:v.objective(vec,self.g,self.y,3,1.,self.rel,.25,.05)
        loss,analytical=fn(w)
        numerical=np.array([(fn(w+e)[0]-fn(w-e)[0])/2e-5 for e in np.eye(18)*1e-5])
        np.testing.assert_allclose(analytical,numerical,atol=1e-7)

    def test_shared_patient_shift(self):
        z=self.rng.normal(size=(72,3))
        shift=self.rng.normal(size=(12,3))[self.pat]
        self.assertAlmostEqual(self.rel.penalty(z,.25,.05)[0],self.rel.penalty(z+shift,.25,.05)[0])

    def test_rank_direction(self):
        z=3*np.eye(3)[self.y]
        self.assertLess(self.rel.penalty(z,0,.05)[0],self.rel.penalty(-z,0,.05)[0])
        self.assertAlmostEqual(self.rel.penalty(z,.25,0)[0],0)

    def test_ids(self):
        y=self.y.copy()
        y[0]=2
        with self.assertRaises(ValueError): v.Relations(y,self.les,self.pat)
        with self.assertRaises(ValueError): v.identifiers(['1',None],2)

    def test_fit(self):
        model=v.fit(self.g,self.l,self.y,self.les,self.pat)
        prob=v.predict(model,self.g,self.l)
        np.testing.assert_allclose(prob.sum(1),1)
        np.testing.assert_allclose(v.predict(model,self.g[:2],self.l[:2]),prob[:2])
        ham=v.fit(self.g,self.l,self.y,self.les+3*self.pat,ranking=0)
        self.assertEqual(ham['informative'],0)

    def test_folds(self):
        seen=np.zeros(len(self.y))
        for tr,va,te in v.patient_folds(self.y,self.pat):
            self.assertFalse(set(self.pat[tr])&set(self.pat[te]))
            self.assertFalse(set(self.pat[va])&set(self.pat[te]))
            seen[te]+=1
        np.testing.assert_array_equal(seen,1)

    def test_weighting(self):
        y=np.array([0,0,0,1])
        cand=np.array([[1.,0.]]*4)
        out=compare(y,['a','a','a','b'],dict(V16=cand,ref=1-cand),np.array([0,0,0,1]),draws=100)[0]
        self.assertAlmostEqual(out["delta"],.5)
        self.assertAlmostEqual(out['equal_group_delta'],0)
        self.assertAlmostEqual(out['fold_mean_delta'],0)
        with self.assertRaises(ValueError):
            compare(y,['a','a','a','b'],dict(V16=cand,ref=1-cand),np.array([0,1,0,1]),draws=10)

    def test_family(self):
        tables={k:[dict(comparator=a,p=.001,delta=.1) for a in CORE] for k in PROTOCOLS}
        rows,win=verdict(tables)
        self.assertTrue(win)
        self.assertAlmostEqual(rows[0]['p_holm'],.024)
        tables['PAD'][0]['delta']=-.1
        self.assertFalse(verdict(tables)[1])
        tables['PAD'].pop()
        with self.assertRaises(ValueError): verdict(tables)

if __name__=='__main__':
    unittest.main()
