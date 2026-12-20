import unittest
import numpy as np
import core
import evaluate as ev
import x2


class Fixture:
    def __init__(self):
        self.pts = {'C2':.65,'presence':.7,'X2':.8}
    def has(self, key):
        return key[0] in self.pts
    def pt(self, key, metric):
        return self.pts[key[0]]
    def d(self, key, metric):
        return np.full(10000,self.pt(key,metric))


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.E = Fixture()
        self.clean = {(a,ds):0. for a in ('presence','X2') for ds in ('pad','bcn')}

    def rows(self):
        return [r for ep in ev.ENDPOINTS for r in ev.endpoint_rows(core,ep,self.E)]

    def test_presence_training(self):
        v = np.tile([0,1,2],12)
        y = np.arange(len(v))%2
        z = x2.training_flags(y,v,'presence')
        np.testing.assert_array_equal(z,(v != 0)[:,None])
        np.testing.assert_array_equal(x2.training_flags(y,v,'X2')[:,0], z[:,0])

    def test_family(self):
        rows = self.rows()
        self.assertEqual(len(rows),9)
        self.assertTrue(all(r['k']==9 for r in rows))
        self.assertAlmostEqual(rows[0]['value'],.05)
        self.assertEqual(set(ev.verdicts(rows,self.clean).values()),{'criterion met'})

    def test_separate_decisions(self):
        self.E.pts['X2'] = .69
        self.assertEqual(ev.verdicts(self.rows(),self.clean),
                         {'X2-A':'criterion met','X2-B':'criterion not met'})
        self.E.pts.update(presence=.64, X2=.75)
        self.assertEqual(ev.verdicts(self.rows(),self.clean),
                         {'X2-A':'criterion not met','X2-B':'criterion met'})

    def test_min_before_subtraction(self):
        def d(key,metric):
            a,side,_ = key
            high = (side=='inside') == (a=='C2')
            return np.full(10000,self.E.pts[a]+(.1 if high else 0))
        self.E.d = d
        self.assertAlmostEqual(self.rows()[0]['lo_adj'],.05)

    def test_missing_arm(self):
        del self.E.pts['X2']
        rows = self.rows()
        self.assertEqual(ev.verdicts(rows,self.clean),
                         {'X2-A':'criterion met','X2-B':'unresolved'})
        self.assertTrue(all(r['k']==9 for r in rows))

    def test_clean_guard(self):
        self.clean['presence','pad'] = -.011
        self.assertEqual(ev.verdicts(self.rows(),self.clean)['X2-A'],'criterion not met')

    def test_hair_required(self):
        rows = self.rows()
        for r in rows:
            if r['endpoint']=='bcn_hair':
                r['lo_adj'] = 0.
        self.assertEqual(set(ev.verdicts(rows,self.clean).values()),{'criterion not met'})


if __name__=='__main__':
    unittest.main()
