"""Three equal dwells per site. Only public measurements enter the estimator."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from math import sin, tau
import numpy as np
from acquisition import Simulator, plan
from active_xy import scan, design
from full_reference import build, fingerprint
from run_experiment import ROOT, DATA

TIMES = (3, 6, 12.5, 25, 50)
OUT = ROOT / "reports" / "transient"


def estimate(readings, settings, duration):
    """Simpson 3/8 for the mean equilibrium shift along the actual trajectory."""
    phases = np.unwrap([r.phase_error_rad for r in readings])
    terms = [r.frequency_shift_hz + settings.amplitude_decay_rate *
             settings.reference_amplitude_pm * sin(r.phase_error_rad) /
             (tau * r.amplitude_pm) for r in readings]
    return (phases[-1]-phases[0])/(tau*duration) + np.dot(terms,[1,3,3,1])/8


class Corrected:
    def __init__(self, sim):
        self.sim = sim
        self.previous = None
        self.raw = []

    def __call__(self, x, y, z, dwell):
        a = self.sim.measure(x,y,z,dwell/3)
        b = self.sim.hold(dwell/3)
        c = self.sim.hold(dwell/3)
        self.raw.append(c.frequency_shift_hz)
        # First site coincides with initialization. Never use a free reset sample.
        value = c.frequency_shift_hz if self.previous is None else estimate(
            [self.previous,a,b,c], self.sim.get_settings(), dwell)
        self.previous = c
        return replace(c, frequency_shift_hz=value)


def collect(args):
    cache, native, target, ms, policy = args
    if target.exists():
        return
    dwell = ms/1000
    budget = dwell*1024
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("FrequencyShift","Current")}
        sim._reader.point = reader.point
        sim.reset(native[1][0],native[0][0],native[2][-1])
        measure = Corrected(sim)
        if policy == "grid":
            rows = []
            for y,x,z in plan(design(budget,16,native)[0]):
                r = measure(x,y,z,dwell)
                rows.append([y,x,z,r.frequency_shift_hz,r.current_na,r.time_s])
            rows = np.array(rows)
        else:
            rows,_ = scan(native,budget,policy,0,measure)
        np.testing.assert_allclose(rows[:,5],np.arange(1,1025)*dwell)
        assert sim.measurement_count == 3072
        reader.h5.clear()
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows[:,:6], raw=measure.raw)
    tmp.replace(target)
    print(ms,policy,flush=True)


def paths(cache):
    files = ["src/transient.py","src/active_xy.py","src/acquisition.py","src/gp_xy.py","src/dwell_sweep.py",
             "src/joint_validation.py","TipVoxel/probe_dynamics.py","TipVoxel/TipVoxel_API.py","TipVoxel/TipVoxel_1_1.py"]
    root = cache/fingerprint([ROOT/name for name in files])
    root.mkdir(exist_ok=True)
    return [(root/f"{ms}-{p}.npz",ms,p) for ms in TIMES for p in ("grid","transfer")]


if __name__ == "__main__":
    cache,native,_ = build()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(collect,[(cache,native,*job) for job in paths(cache)]))
