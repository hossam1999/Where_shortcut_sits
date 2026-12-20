import csv,io,unittest
import numpy as np
import local_map as m
import milk,rule

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(50)
        cls.x=rng.normal(size=(160,18))
        a,b=np.eye(18)[:2]
        cls.ins=cls.x+a+b
        cls.out=cls.x+a-b
        cls.g=np.arange(len(cls.x))
        cls.s=m.fit_map(cls.x,cls.ins,cls.out,cls.g)

    def test_separate_known_artifact_axes(self):
        s=self.s
        np.testing.assert_allclose(s['presence_rho'],1.,atol=1e-10)
        np.testing.assert_allclose(s['location_rho'],1.,atol=1e-10)
        np.testing.assert_allclose(m.block(self.x,s),m.block(self.ins,s),atol=1e-11)
        np.testing.assert_allclose(m.block(self.x,s),m.block(self.out,s),atol=1e-11)
        self.assertGreater(np.linalg.norm(m.block(self.ins,s,'presence')-m.block(self.out,s,'presence')),0.1)
        self.assertGreater(np.linalg.norm(m.block(self.ins,s,'plain')-m.block(self.x,s,'plain')),0.1)

    def test_retain_other_information(self):
        self.assertGreater(np.linalg.norm(m.block(self.x,self.s)-m.block(self.x+np.eye(18)[3],self.s)),0.1)
        np.testing.assert_array_equal(m.extend(self.x,self.s)[:,:18],self.x)

    def test_repeats_and_permutation(self):
        idx=np.r_[np.arange(160)[::-1],np.arange(40)]
        r=m.fit_map(self.x[idx],self.ins[idx],self.out[idx],self.g[idx])
        for k in r: np.testing.assert_allclose(r[k],self.s[k],atol=1e-10)
    def test_no_effect(self):
        r=m.fit_map(self.x,self.x,self.x,self.g)
        np.testing.assert_allclose(m.block(self.x,r),m.block(self.x,r,'plain'))
    def test_degenerate(self):
        r=m.fit_map(self.x,self.ins,self.ins,self.g)
        np.testing.assert_equal(r['location_rho'],np.zeros(m.M))
        with self.assertRaises(ValueError):m.fit_map(self.x,self.ins,self.out,self.g%2)
        with self.assertRaises(ValueError):m.fit_map(self.x,self.ins,self.out,np.full(160,'none'))
    def test_no_query_fitting(self):
        np.testing.assert_allclose(m.block(self.x[:1],self.s),m.block(self.x,self.s)[:1],atol=1e-11)
        np.testing.assert_allclose(m.block(self.x,self.s,batch=3),m.block(self.x,self.s),atol=1e-11)
    def test_t4_order_singletons(self):
        k=np.arange(152)
        pairs=np.stack((k,k+160,k+312),axis=1)
        X=np.vstack([self.x,self.ins[k],self.out[k]])
        s=m.fit_from_t4(X,pairs,160,self.g)
        self.assertEqual(m.extend(X,s).shape,(464,18+m.M))
        with self.assertRaises(ValueError):m.fit_from_t4(X,pairs[:,::-1],160,self.g)
    def test_rule(self):
        x=np.tile([.68,.475,.91,.73],(5,1))
        a,b,c,d=x,x-.014,x-.032,x-.019
        self.assertTrue(all(rule.screen(a,b,c,d).values()))
        self.assertFalse(all(rule.screen(b,a,c,d).values()))
        dis=dict(candidate=a,t4=b,pan=c,v7l=d,t4b=d,plain=b,presence=d)
        rel={k:v[:1] for k,v in dis.items()}
        checks=dict(provenance=True,complete=True,passed_screen=True,duplicate_sensitivity=True,recall_safety=True)
        z=np.tile([.032,.014],(10000,1))
        self.assertEqual(rule.decide(dis,rel,z,checks)['selected'],rule.CANDIDATE)
        z[:200,1]=-.01
        self.assertEqual(rule.decide(dis,rel,z,checks)['selected'],rule.FALLBACK)
        z[:200,0]=np.nan
        with self.assertRaises(ValueError):rule.decide(dis,rel,z,checks)
    def test_milk(self):
        meta=[dict(lesion_id=str(i),isic_id=str(i)+v,image_type=v) for i in range(479) for v in ('dermoscopic','clinical: close-up')]
        ids=list(milk.lesion_order(meta))[::-1]
        p=np.eye(11)[np.arange(479)%11]
        table=list(csv.reader(io.StringIO(milk.submission(meta,ids,p,milk.LABELS))))
        self.assertEqual(len(table),480)
        self.assertEqual(tuple(table[0]),milk.HEADER)
        self.assertEqual(table[-1][0],ids[0])
        np.testing.assert_array_equal(np.array(table[1][1:],float),p[-1])
        with self.assertRaises(ValueError):milk.submission(meta,ids,p,milk.LABELS[::-1])
        with self.assertRaises(ValueError):milk.lesion_order(meta[1:])
    def test_threshold(self):
        y=np.arange(11)
        p=np.eye(11)*.50+.05*(1-np.eye(11))
        self.assertEqual(milk.macro_f1(y,p)[0],1.)
        self.assertEqual(milk.choose_temperature(y,p)[0],1.)
        self.assertEqual(milk.macro_f1(y,np.full_like(p,1./11))[0],0.)
        bad=p.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):milk.macro_f1(y,bad)
if __name__=='__main__':unittest.main()
