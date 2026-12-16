import unittest
import numpy as np
from PIL import Image
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/replication/v15")); import v15core as v


class TestV15(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(16)
        self.im=Image.fromarray(self.r.integers(0,256,(400,400,3),dtype=np.uint8))
        self.m=np.zeros((400,400),bool)
        self.m[140:260,300:390]=True
        self.x={k:self.r.normal(size=(36,5)) for k in ('G','L','F','Z','Fb','Zb')}
        self.y=np.arange(36)%3

    def test_native_pad(self):
        views,meta=v.make_views(self.im,self.m,training=True)
        self.assertEqual(views['F'].size,(400,400))
        self.assertEqual(views['Z'].size,(224,224))
        x,y,u,w=meta['box']
        self.assertTrue(x<=300 and u>=390 and y<=140 and w>=260)
        np.testing.assert_equal(np.array(views['F']),np.array(self.im))

    def test_blur(self):
        views,_=v.make_views(self.im,self.m,training=True)
        a,b=map(np.array,[views['F'],views['Fb']])
        np.testing.assert_equal(a[self.m],b[self.m])
        self.assertLess(b[:70].std(),a[:70].std()/3)
        self.assertEqual(views['Z'].size,views['Zb'].size)

    def test_shape_and_no_test_augmentation(self):
        m=np.ones((450,600),bool)
        views,meta=v.make_views(Image.new('RGB',(600,450)),m)
        self.assertFalse(meta['valid'])
        self.assertEqual(views['F'].size,(400,304))
        self.assertEqual(set(views),{'F','Z'})

    def test_fallback(self):
        for m,fb in [(self.m,True),(self.m*0,False)]:
            views,meta=v.make_views(self.im,m,fb,True)
            self.assertFalse(meta['valid'])
            np.testing.assert_equal(np.array(views['F']),np.array(views['Fb']))

    def test_key_and_mask(self):
        v.verify_keys(['a','b'],['a','b'])
        with self.assertRaises(ValueError): v.verify_keys(['a','b'],['b','a'])
        with self.assertRaises(ValueError): v.verify_keys(['a','a'])
        with self.assertRaises(ValueError): v.make_views(self.im,self.m[:-1])
        with self.assertRaises(ValueError): v.make_views(self.im,self.m*.75)

    def test_gradient(self):
        w=self.r.normal(size=18)
        d=self.r.normal(size=(36,5))
        fn=lambda a:v.objective(a,self.x['G'],self.y,3,2.,d)
        _,grad=fn(w)
        num=np.array([(fn(w+e)[0]-fn(w-e)[0])/2e-5 for e in np.eye(18)*1e-5])
        np.testing.assert_allclose(grad,num,rtol=1e-6,atol=1e-7)

    def test_clean_prediction(self):
        a=v.fit_cpu(self.x,self.y,1.,.5)
        p=v.predict_cpu(a,{k:self.x[k] for k in ('G','L','F','Z')})
        self.assertEqual(p.shape,(36,3))
        np.testing.assert_allclose(p.sum(1),1.)
        np.testing.assert_allclose(v.predict_cpu(a,{k:z[:2] for k,z in self.x.items()}),p[:2])

    def test_identical_pair(self):
        x=dict(self.x,Fb=self.x['F'],Zb=self.x['Z'])
        a=v.fit_cpu(x,self.y,1.,1.,True)
        b=v.fit_cpu(x,self.y,1.,1.,False)
        np.testing.assert_allclose(v.predict_cpu(a,x),v.predict_cpu(b,x),atol=1e-10)

    def test_penalty(self):
        def instability(mode):
            a,g,w=v.fit_cpu(self.x,self.y,1.,1.,mode)
            raw,alt,weights=v._parts(self.x,g,True)
            d=v._transform(alt,a,weights)-v._transform(raw,a,weights)
            return (d@w[:-1]).var(axis=1).mean()
        self.assertLess(instability(True),instability(False))

if __name__=='__main__':
    unittest.main()
