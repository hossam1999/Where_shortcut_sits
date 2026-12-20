import sys, unittest, numpy as np
sys.path.insert(0, "/workspace/milk10k_v1"); import milk as M
from sklearn.metrics import f1_score
class T(unittest.TestCase):
    def test_encode(self):
        r = np.random.default_rng(0); p = r.random((500, 11)); p /= p.sum(1, keepdims=True); q = M.encode(p)
        self.assertTrue(((q >= 0.5).sum(1) == 1).all()); np.testing.assert_array_equal((q >= 0.5).argmax(1), p.argmax(1))
        self.assertTrue(((q >= 0) & (q <= 1)).all())
        y = r.integers(0, 11, 500); self.assertAlmostEqual(M.macro_f1(y, q), f1_score(y, p.argmax(1), labels=list(range(11)), average="macro", zero_division=0))
    def test_lesion_mean(self):
        P = np.array([[1., 0], [0, 1], [.2, .8], [.4, .6]]); P = np.pad(P, ((0, 0), (0, 9))); les, Pl = M.lesion_probs(None, np.array(["b", "a", "b", "a"]), P)
        self.assertEqual(list(les), ["a", "b"]); np.testing.assert_allclose(Pl[:, :2], [[.2, .8], [.6, .4]])
    def test_table(self):
        d = M.table(); self.assertEqual((d.part == "train").sum(), 10480); self.assertEqual((d.part == "test").sum(), 958)
        tr, f = M.folds(d.assign(feasible=True)); self.assertEqual(len(set(f)), 5)
        for k in range(5): self.assertEqual(len(set(tr.y[f != k])), 11)
if __name__ == "__main__": unittest.main()
