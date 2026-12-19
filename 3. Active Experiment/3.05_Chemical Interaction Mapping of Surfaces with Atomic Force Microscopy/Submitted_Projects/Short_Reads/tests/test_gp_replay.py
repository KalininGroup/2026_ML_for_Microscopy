import unittest
import numpy as np
from fixed_routes import ROUTES,route
from gp_xy import predict,kernel


class GPTests(unittest.TestCase):
    def test_paths(self):
        axes = (np.arange(8),np.arange(8),30*np.linspace(0,1,16)**2)
        paths = [route(axes,m) for m in ROUTES]
        for path,travel in zip(paths,[30,3810,1920]):
            self.assertEqual(len(set(map(tuple,path))),1024)
            self.assertEqual(set(map(tuple,path)),set(map(tuple,paths[0])))
            self.assertAlmostEqual(abs(np.diff(path[:,2])).sum(),travel)

    def test_masked_synthetic(self):
        grid=np.stack(np.meshgrid(np.arange(8),np.arange(8)),axis=-1).reshape(-1,2)
        y,x=grid.T
        signal=np.stack([np.sin(x/3)+np.cos(y/4),2*x-y+3],axis=1)
        held=(x%3==1)&(y%3==1)
        for method in ("iso","ard","plane"):
            mu,sd,fit=predict(grid[~held],signal[~held],grid[held],method)
            self.assertTrue(np.all(np.isfinite(sd)&(sd>=0)))
            self.assertTrue(np.all(fit>0))
            self.assertLess(np.mean(abs(mu-signal[held])),.15)
            if method=="plane":
                np.testing.assert_allclose(mu[:,1],signal[held,1],atol=1e-9)

    def test_direct_solve(self):
        x=np.array([[0.,0.],[0.,7.],[7.,0.],[7.,7.]])
        obs=np.array([[1.],[3.],[4.],[2.]])
        query=np.array([[2.,5.]])
        m,s,fit=predict(x,obs,query,"iso")
        ly,lx,noise,var=fit[0]
        K=kernel(x,x,[ly,lx])+(noise+1e-9)*np.eye(len(x))
        k=kernel(query,x,[ly,lx])
        np.testing.assert_allclose(m,obs.mean()+k@np.linalg.solve(K,obs-obs.mean()))
        np.testing.assert_allclose(s**2,var*(1-k@np.linalg.solve(K,k.T)))
