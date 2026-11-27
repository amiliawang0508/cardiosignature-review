import unittest
import numpy as np
from cardiosignature import signature, features, partition, synthetic_data, corrupt

class SignatureTests(unittest.TestCase):
    def test_straight_line(self):
        v=np.array([1.,2.,-1.]);p=np.array([[np.zeros(3),v]])
        want=np.r_[v,np.outer(v,v).ravel()/2,np.einsum('i,j,k->ijk',v,v,v).ravel()/6]
        np.testing.assert_allclose(signature(p)[0],want)
    def test_chen_identity(self):
        p=np.array([[[0.,0.,0.],[.25,1.,.8],[.7,-.3,2.],[1.,.2,3.]]]);a=signature(p[:,:2])[0];b=signature(p[:,1:])[0]
        a1,b1=a[:3],b[:3];a2,b2=a[3:12].reshape(3,3),b[3:12].reshape(3,3)
        merged=np.r_[a1+b1,(a2+b2+np.outer(a1,b1)).ravel(),a[12:]+b[12:]+np.einsum('ij,k->ijk',a2,b1).ravel()+np.einsum('i,jk->ijk',a1,b2).ravel()]
        np.testing.assert_allclose(signature(p)[0],merged,atol=1e-12)
    def test_no_group_overlap(self):
        _,y,g,*_=synthetic_data();tr,va,te=partition(g,y)
        self.assertEqual(len(set(g[tr])&set(g[va])),0);self.assertEqual(len(set(g[tr])&set(g[te])),0);self.assertEqual(len(set(g[va])&set(g[te])),0)
    def test_features_and_snr(self):
        w,*_=synthetic_data(); w=w[:8];f=features(w);self.assertEqual(f['signature_L3'].shape,(8,39));self.assertEqual(f['signature_L2'].shape,(8,12));self.assertTrue(all(np.isfinite(x).all() for x in f.values()))
        noise=corrupt(w,10,3)-w;actual=10*np.log10(np.mean((w-w.mean(1,keepdims=True))**2,axis=1)/np.mean(noise**2,axis=1));np.testing.assert_allclose(actual,10)
if __name__=='__main__':unittest.main()
