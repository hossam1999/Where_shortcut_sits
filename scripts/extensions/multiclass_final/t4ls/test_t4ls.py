import sys, unittest, numpy as np, torch
sys.path.insert(0, "/workspace/wt_ext/scripts/replication/v7l_p1"); sys.path.insert(0, "/workspace/t4_ls_v1")
import boot, t4ls
from sklearn.metrics import f1_score, recall_score, balanced_accuracy_score

class T(unittest.TestCase):
    def test_per_class_and_weights(self):
        r = np.random.default_rng(1); y = np.tile(np.arange(9), 20); P = r.random((len(y), 9)); P /= P.sum(1, keepdims=True)
        W = boot.lesion_weights(np.repeat(np.arange(60), 3), 5, r)
        m = t4ls._metrics(boot, y, P, W)
        for b in range(5):
            j = np.repeat(np.arange(len(y)), W[b].numpy().astype(int)); yy, zz = y[j], P[j].argmax(1)
            np.testing.assert_allclose(m["wf1"][b], f1_score(yy, zz, average="weighted"), atol=1e-12)
            np.testing.assert_allclose(m["bacc"][b], balanced_accuracy_score(yy, zz), atol=1e-12)
            pcf = f1_score(yy, zz, average=None, labels=range(9), zero_division=0); pcr = recall_score(yy, zz, average=None, labels=range(9), zero_division=0)
            np.testing.assert_allclose([m[f"f1_{c}"][b] for c in range(9)], pcf, atol=1e-12)
            np.testing.assert_allclose([m[f"recall_{c}"][b] for c in range(9)], pcr, atol=1e-12)
    def test_lesion_shared(self):
        W = boot.lesion_weights(np.array(["a", "b", "a", "c"]), 50, np.random.default_rng(0)).numpy()
        np.testing.assert_array_equal(W[:, 0], W[:, 2])

if __name__ == "__main__": unittest.main()
