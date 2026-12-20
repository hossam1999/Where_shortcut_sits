import unittest
import pathlib
import sys
import subprocess
import tempfile
import json
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, average_precision_score, roc_auc_score
import pilot as p

def fixture():
    rng=np.random.default_rng(10)
    y=np.repeat(np.arange(9),np.repeat(np.arange(15,24),1)*2)
    z=rng.normal(size=(len(y),9))+np.eye(9)[y]
    q=np.exp(z); q/=q.sum(1,keepdims=True)
    return dict(y=y,image=np.array(['i'+str(i) for i in range(len(y))]),
        lesion=np.array(['l'+str(i//2) for i in range(len(y))]),
        split=np.array("rs0"),partition=np.array("validation"),
        class_names=np.array(list("ABCDEFGHI")),t4=q,r0=q.copy(),r7=q.copy())

class PilotTest(unittest.TestCase):
    def test_metrics(self):
        d=fixture(); y=d["y"]; a=d["t4"].argmax(1)
        np.testing.assert_allclose(p.stats(y,a),[f1_score(y,a,average="weighted"),balanced_accuracy_score(y,a)])
    def test_ranks(self):
        d=fixture(); y=d["y"]; q=d["t4"]; a,b=p.coefficients(y,q)
        self.assertTrue(np.all(a>0))
        for i in range(9):
            for metric in (average_precision_score,roc_auc_score):
                self.assertEqual(metric(y==i,q[:,i]),metric(y==i,q[:,i]*a[i]+b[i]))
    def test_pairing(self):
        d=fixture(); original=d["t4"].copy(); r=p.assess(d)
        self.assertEqual(r['r0'],r['t4'])
        np.testing.assert_array_equal(original,d["t4"])
        for key in ('t4','r0','r7','image','lesion','y'):
            d[key]=d[key][::-1]
        self.assertEqual(p.assess(d),r)
    def test_reject(self):
        for key,val in [('partition',np.array('test')),('image',np.array(['x']*342)),('t4',np.zeros((342,9))),('test_y',np.array([1])),('class_names',np.array(['x']*9))]:
            d=fixture();d[key]=val
            with self.assertRaises(ValueError):p.check(d,'rs0')
    def test_missing_class(self):
        d=fixture();y=d['y'];k=y>0
        with self.assertRaises(ValueError):p.coefficients(y[k],d["t4"][k])
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            for k in range(5):
                d=fixture();d['split']=np.array('rs'+str(k))
                np.savez(pathlib.Path(td)/('rs%d_validation.npz'%k),**d)
            s=subprocess.check_output([sys.executable,p.__file__,td])
            result=json.loads(s)
            self.assertEqual(result['verdict'],'STOP')
            self.assertEqual(len(result['splits']),5)
if __name__=="__main__": unittest.main()
