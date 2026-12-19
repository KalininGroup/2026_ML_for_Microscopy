import unittest
import numpy as np
from twin import Settings, scan, force, separate
from experiments import landscape
from reversal import srs_lag


class Physics(unittest.TestCase):
    def test_force_and_cutoff(self):
        self.assertEqual(force(0,2,.4,.3),-.4)
        self.assertAlmostEqual(force(.3,2,.4,.3),-.1)
        self.assertAlmostEqual(force(-1,2,.4,.3),1.6)
        self.assertAlmostEqual(force(-1e-8,2,.4,.3),force(1e-8,2,.4,.3))

    def test_contact_balance_in_SI(self):
        for e in (.5,3):
            r=scan([0,0],e)
            delta=(3*2.3e-9/(4*e*1e9*np.sqrt(12e-9)))**(2/3)
            self.assertAlmostEqual(r["z_nm"][-1],-2/3-delta*1e9,places=5)
            self.assertAlmostEqual(r["mean_nN"][-1],2.,places=5)

    def test_free_resonance(self):
        cfg=Settings(mode='tapping',kp=0,ki_hz=0,kd_s=0)
        r=scan([-20],adhesion_nN=0,cfg=cfg)
        self.assertAlmostEqual(r["amplitude_nm"][0],6,places=4)
        self.assertAlmostEqual(r["phase_deg"][0],90,places=3)

    def test_tapping_refinement(self):
        for mod in (.5,3.):
            peaks=[]
            for steps in (96,192,384):
                r=scan([0]*6,mod,cfg=Settings(mode="tapping",steps=steps),waveform=True)
                self.assertAlmostEqual(r["amplitude_nm"][-1],4.8,places=5)
                self.assertLess(r["gap_nm"][-1].min(),0)
                self.assertGreater(r["gap_nm"][-1].max(),0)
                peaks.append(r["peak_nN"][-1])
            self.assertLess(np.ptp(peaks)/peaks[-1],.001)

    def test_speed_and_reversal(self):
        _,h=landscape()
        err=[]
        for n in (16,2):
            p=Settings(cycles=n)
            u=scan(h,cfg=p)["z_nm"]
            v=scan(h[::-1],cfg=p)["z_nm"][::-1]
            err.append(np.std(u-h))
            lag,coh=srs_lag(u,v)
            self.assertGreater(lag,0)
            self.assertGreater(coh,.7)
        self.assertGreater(err[1],err[0])

    def test_material_map_and_two_loads(self):
        h=np.zeros((2,36))
        h[1,12:]=.6
        e=np.where(np.arange(36)<12,.5,3.)
        pair=[]
        for load in (1,4):
            z=scan(h,e,cfg=Settings(load_nN=load,cycles=16))['z_nm']
            pair.append(z-z[:,:1])
        np.testing.assert_allclose(separate(*pair,1,4)[:,-1],h[:,-1],atol=1e-5)

    def test_invalid_inputs(self):
        for bad in ([],[np.nan],[[[0]]]):
            with self.assertRaises(ValueError):
                scan(bad)
        for kwargs in (dict(mode="bad"),dict(cycles=0),dict(k=-1),dict(steps=8)):
            with self.assertRaises(ValueError):
                Settings(**kwargs)
        with self.assertRaises(ValueError):
            scan([0],0)
        with self.assertRaises(ValueError):
            separate([0],[1],4,1)


if __name__=="__main__":
    unittest.main()
