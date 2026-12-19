import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import kron
from acquisition import acquire, plan
from test_probe_dynamics import fixture
from reconstruction import reconstruct
from physics import invert
from score1024 import basis, profiles, score


class FullGridTests(unittest.TestCase):
    def test_mapped_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(Path(tmp)/"test.h5")
            with h5py.File(path) as f:
                for name in ("Current","FrequencyShift"):
                    np.save(Path(tmp)/(name+".npy"),f[name][:])
            for mode in ("dynamic","equilibrium"):
                args = (path,([0.,9.2],[0.,2.1],[0.,2.5,6.]),.05,mode)
                np.testing.assert_array_equal(acquire(*args),acquire(*args,signal_cache=Path(tmp)))

    def test_full_vs_separable(self):
        sample = ([0.,1.],[0.,.4,1.],[0.,.05,.6,1.])
        target = tuple(np.linspace(0,1,n) for n in (5,7,49))
        rows = np.zeros((24,6))
        rows[:,:3] = plan(sample)
        rows[:,3] = np.random.default_rng(1).normal(size=24)
        params = (28520.,40e-12,2080.)
        df,_ = reconstruct(rows,target)
        dense = (df,*invert(target[-1]*1e-10,df,*params))
        xy = kron(basis(sample[0],target[0]),basis(sample[1],target[1]),format="csr")
        for expected,v in zip(dense,profiles(rows,sample,target,"linear",params)):
            np.testing.assert_allclose(xy@v,expected.reshape(35,-1),rtol=1e-8,atol=abs(expected).max()*1e-12)
        p = profiles(rows,sample,target,"pchip",params)[0]
        np.testing.assert_allclose(xy@p,reconstruct(rows,target,"pchip")[0].reshape(35,-1))
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p[:,0],
                                   rows[np.lexsort(rows[:,[2,1,0]].T),3][::4])

    def test_streaming_holdout(self):
        x = np.arange(600).reshape(300,2)
        from scipy.sparse import eye
        mask = np.arange(300)>0
        got = score(np.zeros_like(x),eye(300,format="csr"),x,mask,1)
        np.testing.assert_allclose(got,[np.sqrt(np.mean(a**2)) for a in (x,x[1:],x[:,0])])
