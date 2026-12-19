"""Independent equilibrium transfer check and policy invariants."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.distance import pdist
from scipy.interpolate import PchipInterpolator
from active_xy import choose, grid, domain, scan, split, design, build
from active_eval import reconstruct, rms, write, invert, MEV
from fixed_routes import route


def synthetic(x,y,z):
    ring = np.exp(-((np.hypot(x-8,y-10)-3.1)/.95)**2)
    spot = np.exp(-((x-14)**2+2*(y-6)**2)/3)
    return (-4+3*ring-2*spot)*np.exp(-z/2), np.exp(ring+spot-2*z)


def instrument():
    elapsed = 0.
    def read(x,y,z,dwell):
        nonlocal elapsed
        elapsed += dwell
        df,current = synthetic(x,y,z)
        return SimpleNamespace(frequency_shift_hz=df,current_na=current,time_s=elapsed)
    return read


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.native = (np.arange(200)/10,np.arange(200)/10,np.linspace(0,30,3001))
        self.q,self.anchors = domain(self.native)

    def test_exclusion(self):
        idx = np.arange(2,200,5)
        mask = np.logical_or.reduce(split(idx))
        y,x = np.where(mask)
        ok = np.zeros((200,200),bool)
        ok[tuple(np.rint(self.q.T*10).astype(int))] = True
        for a in (-1,0,1):
            for b in (-1,0,1):
                self.assertFalse(ok[idx[y]+a,idx[x]+b].any())

    def test_gate_and_spacing(self):
        axes = tuple(np.linspace(0,19.9,51) for _ in range(2))
        h = np.column_stack([self.anchors,np.full(16,6.),np.sin(self.anchors[:,0]),np.arange(16)])
        def batch(name):
            return choose(h,self.q,axes,name,np.random.default_rng(1),None)
        np.testing.assert_array_equal(batch("signal"),batch("fusion"))
        h[:,2] = 1
        a = batch("fusion")
        self.assertTrue(a[:,5].max()>0)
        self.assertGreaterEqual(pdist(np.vstack([self.anchors,a[:,:2]])).min(),19.9/14)
        h[:,4] = 0
        np.testing.assert_array_equal(batch("signal"),batch("fusion"))

    def test_repeat(self):
        def run():
            return scan(self.native,25.6,"fusion",0,instrument())[0]
        a = run()
        np.testing.assert_array_equal(a,run())
        np.testing.assert_array_equal(np.bincount(a[:,6].astype(int)),[256]+[128]*6)
        self.assertAlmostEqual(a[-1,5],25.6)


def transfer():
    _,native,params = build()
    axes,_ = design(25.6,16,native)
    idx = np.arange(2,200,5)
    q = grid([a[idx] for a in native[:2]])[split(idx)[2].ravel()]
    z = native[2]
    truth = synthetic(q[:,1,None],q[:,0,None],z)[0]
    ref = invert(z*1e-10,truth,*params)[1]
    out = []
    for p in ("grid","signal","fusion","transfer"):
        if p=="grid":
            points = route(axes,"planes")
            rows = np.column_stack([points,synthetic(*points[:,[1,0,2]].T)[0]])
        else:
            rows,_ = scan(native,25.6,p,0,instrument())
        for m in ("triangle","iso"):
            df = PchipInterpolator(axes[2],reconstruct(rows,q,m),axis=1)(z)
            u = invert(z*1e-10,df,*params)[1]
            out.append(dict(policy=p,method=m,energy_meV=rms((ref-u)/MEV),near_Hz=rms((df-truth)[:,z<=5])))
    write("synthetic.csv",out)


if __name__=="__main__":
    transfer()
