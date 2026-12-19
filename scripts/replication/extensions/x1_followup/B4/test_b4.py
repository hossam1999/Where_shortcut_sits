import unittest
import numpy as np
from scipy.optimize import approx_fprime
from scipy.special import softmax
import b4_head as b


class TestB4(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)
        self.x = self.rng.normal(size=(42, 5))
        self.y = np.repeat([0, 1, 2], [24, 12, 6])

    def test_gradient_all_arms(self):
        v = self.rng.normal(size=18)
        for arm in b.ARMS:
            args = self.x, self.y, 3, 1.3, *b.design(self.y, 3, arm)[1:]
            grad = b.objective(v, *args)[1]
            numerical = approx_fprime(v, lambda u: b.objective(u, *args)[0], 1e-7)
            np.testing.assert_allclose(grad, numerical, atol=3e-6)

    def test_permutation(self):
        perm = np.array([2, 0, 1])
        a = b.fit(self.x, self.y, 3, 1)
        d = b.fit(self.x, perm[self.y], 3, 1)
        np.testing.assert_allclose(a.predict_proba(self.x), d.predict_proba(self.x)[:,perm], atol=1e-8)

    def test_counts_and_normalization(self):
        prior, m, w = b.design(self.y, 3, 'b4')
        self.assertTrue(m[0] < m[1] < m[2] == .5)
        np.testing.assert_allclose(b.design(self.y, 3, 'uniform')[1], prior @ m)
        self.assertAlmostEqual(b.design(self.y, 3, 'sqrt_weight')[2].sum(), len(self.y))

    def test_balanced_equivalence(self):
        yy = np.arange(len(self.y)) % 3
        a, d = [b.fit(self.x, yy, 3, 2, rule) for rule in ('uniform','b4')]
        np.testing.assert_allclose(a.params, d.params, atol=1e-8)

    def test_prediction(self):
        h = b.fit(self.x, self.y, 3, 1.)
        manual = softmax(self.x @ h.params[:-1] + h.params[-1], axis=1)
        np.testing.assert_allclose(h.predict_proba(self.x), manual)
        np.testing.assert_array_equal(h.decide(self.x, .5), (manual/h.prior**.5).argmax(1))
        with self.assertRaises(ValueError):
            b.b1_tau(h, self.x, self.y)

    def test_invalid(self):
        for y in (self.y[1:], self.y*2, self.y.astype(float)):
            with self.assertRaises(ValueError):
                b.fit(self.x, y, 3, 1)
        with self.assertRaises(ValueError):
            b.fit(self.x, self.y, 4, 1)

    def test_selection(self):
        h = b.fit(self.x, self.y, 3, 1, 'ce')
        val = self.rng.normal(size=(45,5))
        y = np.arange(45)%3
        t = b.b1_tau(h, val, y)
        self.assertGreaterEqual(np.mean(h.decide(val,t)==y), np.mean(h.decide(val,0)==y)-.01)

    def test_split_group_rejected(self):
        with self.assertRaises(ValueError):
            b.paired_bacc(self.y, self.y, self.y, np.arange(42)//2, 3, strata=np.arange(42)%2)

    def test_paired_bootstrap(self):
        g = np.arange(len(self.y))//2
        p = np.zeros_like(self.y)
        d, vals = b.paired_bacc(self.y, self.y, p, g, 3, strata=g%2, draws=500)
        d2, vals2 = b.paired_bacc(self.y, p, self.y, g, 3, strata=g%2, draws=500)
        self.assertAlmostEqual(d, 2/3)
        self.assertAlmostEqual(d, -d2)
        np.testing.assert_allclose(vals, -vals2, equal_nan=True)
        self.assertTrue(np.isnan(vals).any())


if __name__ == '__main__':
    unittest.main()
