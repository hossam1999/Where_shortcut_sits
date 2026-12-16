import unittest
import numpy as np
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/replication/v14"))
from v14core import _pairs, Bank, adjust, fit_strength, concordance, views, crossfit, CAP


class Tests(unittest.TestCase):
    def test_shapes(self):
        blocks=views(np.zeros((2,1024)),np.zeros((2,7168)))
        self.assertEqual([u.shape[1] for u in blocks],[1024,2048,2048,1536,1536])

    def test_pairs(self):
        s=np.repeat(np.linspace(.5,.2,9),2)
        g=np.arange(18).astype(str)
        g[1]=g[0]; g[5]=g[3]
        p=_pairs(s,np.arange(18)%2,g,'2',0,1)
        self.assertEqual(len(p),5)
        self.assertEqual(len(np.unique(g[p])),10)
        self.assertNotIn('2',g[p])
        self.assertTrue((abs(s[p[:,0]]-s[p[:,1]])<=.025).all())
        self.assertEqual(len(_pairs(s,np.arange(18)%2,g,'2',1,4)),0)

    def test_fallback(self):
        x=np.ones((4,3)); q=x[:1]
        bank=Bank([x]*5,np.array([0,1,0,1]),np.arange(4))
        e=bank.evidence([q]*5,['x'],[[.52,.48]])
        self.assertEqual(e['pairs'][0],2)
        self.assertEqual(e['raw'][0],0)
        np.testing.assert_equal(adjust([[.52,.48]],e['raw'],1,CAP),[[.52,.48]])

    def test_sign_and_bound(self):
        p=np.array([[.4,.35,.25],[.4,.35,.25],[.81,.12,.07]])
        z=adjust(p,[1.,-1.,1.],.01,CAP)
        np.testing.assert_equal(z.argmax(1),[1,0,0])
        np.testing.assert_allclose(z.sum(1),1.)
        self.assertAlmostEqual((z[0,1]/z[0,0])/(.35/.4),3)
        np.testing.assert_allclose(concordance([.1,.2,-.5],[-.1,.3,-.1]),[0,.2,-.1])

    def test_signal(self):
        y=np.arange(20)%2
        x=np.ones((20,2))
        l=np.stack([y,1-y],axis=1)
        bank=Bank([x,l,l,l,l],y,np.arange(20))
        e=bank.evidence([x[:2]]+[l[:2]]*4,['x','z'],[[.55,.45]]*2)
        self.assertTrue(e['raw'][0]<0<e['raw'][1])
        e=bank.evidence([x[:2],l[:2],l[1::-1],l[:2],l[1::-1]],['x','z'],[[.55,.45]]*2)
        np.testing.assert_equal(e['raw'],np.zeros(2))

    def test_calibration(self):
        p=np.tile([.51,.49],(32,1))
        self.assertEqual(fit_strength(p,np.zeros(32,int),np.ones(32))['beta'],0.)
        self.assertAlmostEqual(fit_strength(p,np.ones(32,int),np.ones(32))['beta'],CAP)

    def test_crossfit(self):
        groups=np.repeat(np.arange(100),2)
        y=groups%2
        x=np.ones((len(y),2))
        l=np.stack([y,1-y],axis=1)
        def callback(i,j):
            self.assertFalse(set(groups[i])&set(groups[j]))
            return np.tile([.53,.47],(len(j),1))
        params,p,r=crossfit([x,l,l,l,l],y,groups,callback)
        np.testing.assert_equal(adjust(p,r,**params).argmax(1),y)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Bank([np.ones((2,1))]*5,np.array([0,1]),['1',None])
        with self.assertRaises(ValueError):
            adjust([[.2,.5]],[1.],1.,0.)


if __name__=='__main__':
    unittest.main()


class Controls(unittest.TestCase):
    def test_modes_default_identical_and_controls_run(self):
        from v14core import Bank
        rng = np.random.default_rng(0); n = 60; y = np.arange(n) % 2; g = np.arange(n).astype(str)
        X = [rng.normal(size=(n, d)) for d in (8, 4, 4, 3, 3)]
        bank = Bank([x[:40] for x in X], y[:40], g[:40]); q = [x[40:] for x in X]; p = np.tile([.55, .45], (20, 1))
        e0 = bank.evidence(q, g[40:], p); e1 = bank.evidence(q, g[40:], p, mode="matched")
        np.testing.assert_equal(e0["raw"], e1["raw"])
        eu = bank.evidence(q, g[40:], p, mode="unmatched"); ea = bank.evidence(q, g[40:], p, mode="average")
        assert (eu["pairs"] == 5).all()
        m = ea["pairs"] >= 3; np.testing.assert_allclose(ea["raw"][m], (ea["masked"][m] + ea["zoom"][m]) / 2)
        with self.assertRaises(ValueError): bank.evidence(q, g[40:], p, mode="x")

    def test_crossfit_modes(self):
        from v14core import crossfit
        groups = np.repeat(np.arange(100), 2); y = groups % 2; x = np.ones((len(y), 2)); l = np.stack([y, 1 - y], axis=1)
        par, p, raw, fo = crossfit([x, l, l, l, l], y, groups, lambda i, j: np.tile([.53, .47], (len(j), 1)), modes=("matched", "unmatched", "average"))
        assert set(par) == {"matched", "unmatched", "average"} and set(fo) == set(range(5))
