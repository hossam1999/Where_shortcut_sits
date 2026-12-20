"""Run with the existing repository's a7_a8_pad folder on PYTHONPATH."""
import unittest
import numpy as np
import core
import x2


class TestX2(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.o = np.arange(120)
        self.y = self.o % 2
        self.v = self.o % 3
        self.rows = self.o + 120*self.v
        z = rng.normal(size=(120, 13))
        z[:, 0] += self.y
        z[:, 1] += 4*(self.v != 0)
        z[:, 2] += 3*((self.v == 1)*1. - (self.v == 2))
        self.B = [z[:, :4], z[:, 4:]]

    def fit(self, mode="X2", rows=None):
        return x2.fit_split(core, self.B, self.y, self.o,
                            self.rows if rows is None else rows, 1., mode)

    def test_reference(self):
        expected = core.PairHead(1.).fit(self.B, self.y, self.o, np.full(120,-1))
        np.testing.assert_allclose(self.fit("C2").predict_proba(self.B),
                                   expected.predict_proba(self.B), atol=1e-10, rtol=0)

    def test_removes_two_directions(self):
        model = self.fit()
        self.assertLess(model.residual_ratio, 1e-8)
        a = x2.training_flags(self.y, self.v, 'X2')
        p = np.column_stack(self.fit('presence').transform(self.B))
        self.assertGreater(np.linalg.norm(x2._cross(p, self.y, a)[:,1]), .1)

    def test_swap_locations(self):
        alt = self.o + 120 * np.choose(self.v, [0,2,1])
        np.testing.assert_allclose(self.fit(rows=alt).predict_proba(self.B),
                                   self.fit().predict_proba(self.B), atol=1e-7)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            self.fit(rows=np.roll(self.rows,1))

    def test_label_free_inference(self):
        model = self.fit()
        p = model.predict_proba([b[:7] for b in self.B])
        np.testing.assert_allclose(p, model.predict_proba(self.B)[:7], atol=1e-9)
        np.testing.assert_allclose(p.sum(1), 1.)

    def test_unbalanced(self):
        broken = self.rows.copy()
        broken[:15] = self.o[:15]
        with self.assertRaises(ValueError):
            self.fit(rows=broken)

    def test_nonfinite(self):
        model = self.fit()
        self.B[0][0, 1] = np.nan
        with self.assertRaises(ValueError):
            model.predict_proba(self.B)


if __name__ == "__main__":
    unittest.main()
