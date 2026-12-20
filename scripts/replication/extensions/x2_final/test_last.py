"""Synthetic tests. Use the pinned repository core directory on PYTHONPATH."""
import numpy as np
import unittest
import core
import last_arms as L
import last_decision as D


def rows_c2(name, S, ids):
    B,y,o,v,A = S['trip']
    n = S['n_orig']
    r = np.arange(n) + n*(np.arange(n)%3)
    return [b[r] for b in B], y[r], o[r], r


def support(A,y):
    return [j for j in range(A.shape[1]) if all(
        ((y==c)&(A[:,j]==v)).sum()>=3 for c in (0,1) for v in (0,1))]


def fixture_state(x,y,a,shrink=.1):
    # Small fixture only. Production uses the repository leace_state.
    X, Z = x.copy(), a.astype(float).copy()
    for c in (0,1):
        X[y==c] -= X[y==c].mean(0)
        Z[y==c] -= Z[y==c].mean(0)
    s = X.T@X/len(x)
    l,V = np.linalg.eigh((1-shrink)*s+shrink*np.mean(s.diagonal())*np.eye(len(s)))
    h = (V/np.sqrt(l))@V.T
    u,d,_ = np.linalg.svd(h@(X.T@Z/len(x)),full_matrices=False)
    u = u[:,d>1e-10*max(d.max(),1e-30)]
    return x.mean(0), h@u, u.T@np.linalg.inv(h), d, u.shape[1]


class Training(unittest.TestCase):
    def setUp(self):
        n = 120
        self.ids = np.arange(n).astype(str)
        y = np.arange(n)%2
        v = np.repeat([0,1,2],n)
        flag = (np.arange(n)//4)%2
        A = np.column_stack((v!=0,np.tile(flag,3))).astype(int)
        Z = np.random.default_rng(53).normal(size=(3*n,10))
        Z[:,0:2] += 3*A
        self.S = dict(n_orig=n, trip=([Z[:,:3],Z[:,3:]], np.tile(y,3),
                                      np.tile(np.arange(n),3),v,A))

    def fit(self,mode='X2-C',verdict=None):
        return L.fit(core,fixture_state,rows_c2,support,self.S,self.ids,3.,
                     mode,c_verdict=verdict)

    def test_baseline(self):
        self.S['trip'] = (*self.S['trip'][:4],self.S['trip'][4][:,:1])
        m = self.fit()
        self.assertTrue(m.record['identity_A'])
        self.assertEqual(m.record['rank'],1)
        blocks,y,o,r = rows_c2('C2',self.S,self.ids)
        fn = core.leace_dxd(np.column_stack(blocks),y,self.S['trip'][4][r])
        np.testing.assert_allclose(np.column_stack(m.transform(blocks)),
            fn(np.column_stack(blocks)),atol=1e-10)

    def test_restored_state(self):
        m = self.fit()
        self.assertEqual(m.record['rank'],2)
        pred = L.restore(core,m.state()).predict_proba(self.S['trip'][0])
        np.testing.assert_allclose(pred,m.predict_proba(self.S['trip'][0]),atol=1e-12)

    def test_fallback_only(self):
        for decision in (None,'criterion met','unresolved','inconclusive'):
            with self.assertRaises(PermissionError):
                self.fit('X2-D',decision)

    def test_fallback_size(self):
        m = self.fit('X2-D','failed')
        self.assertEqual((m.record['map_rows'],m.record['head_rows']),(360,120))
        B,y,_,_,A = self.S['trip']
        q = core.leace_dxd(np.column_stack(B),y,A)
        np.testing.assert_allclose(np.column_stack(m.transform(B)),q(np.column_stack(B)),atol=1e-10)

    def test_rare_flag(self):
        A = self.S['trip'][4]
        A[:,1] = np.tile(np.arange(120)<4,3)
        self.assertEqual(self.fit('X2-D','failed').record['flags'],[0])

    def test_misaligned_flags(self):
        self.S['trip'][4][-1,1] ^= 1
        with self.assertRaises(ValueError):
            self.fit()

    def test_bad_ids(self):
        self.ids[0] = self.ids[1]
        with self.assertRaises(ValueError):
            self.fit()

    def test_one_block(self):
        self.S['trip'] = ([np.column_stack(self.S['trip'][0])],*self.S['trip'][1:])
        self.assertEqual(self.fit().widths,(10,))


class E:
    def __init__(self,ep):
        self.ep = ep
    def has(self,k):
        return True
    def pt(self,k,m):
        return dict(presence=.45 if self.ep.startswith('cbd') else .69,
                    T2=.69,T4=.70,**{'X2-C':.685,'X2-D':.69})[k[0]]
    def d(self,k,m):
        return np.full(10000,self.pt(k,m))


class Gates(unittest.TestCase):
    def setUp(self):
        self.r = [r for ep in D.ENDPOINTS for r in D.summarize(core,E(ep),ep,'X2-C')]
    def test_pass(self):
        self.assertEqual(D.verdict(self.r,'X2-C'),'criterion met')
    def test_gap_to_t2(self):
        self.r[1]['delta'] = -.023
        self.assertEqual(D.verdict(self.r,'X2-C'),'failed')
    def test_guard(self):
        self.r[-3]['delta'] = -.011
        self.assertEqual(D.verdict(self.r,'X2-C'),'failed')
    def test_ambiguous(self):
        self.r[0]['lo'] = -.01
        self.assertEqual(D.verdict(self.r,'X2-C'),'inconclusive')
    def test_missing(self):
        self.assertEqual(D.verdict(self.r[:-1],'X2-C'),'unresolved')
    def test_d_family(self):
        rows = [r for ep in D.ENDPOINTS for r in D.summarize(core,E(ep),ep,'X2-D')]
        self.assertEqual(sum(r['k']==4 for r in rows+self.r),4)
        self.assertEqual(D.verdict(rows,'X2-D'),'criterion met')


if __name__=='__main__':
    unittest.main()
