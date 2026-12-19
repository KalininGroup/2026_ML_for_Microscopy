"""P0 only: fixed routes, identical positions, one reset per dynamic run."""
from copy import copy
from pathlib import Path
import numpy as np
from acquisition import Simulator, plan
from dwell_sweep import BUDGETS, design
from full_reference import build, fingerprint
from run_experiment import ROOT, DATA

ROUTES = ("planes","columns","alternating")


def route(axes, name):
    if name=="planes":
        return plan(axes)
    if name not in ROUTES:
        raise ValueError(name)
    xy = plan((*axes[:2],[0]))[:,:2]
    z = axes[2][::-1]
    return np.array([(y,x,h) for i,(y,x) in enumerate(xy)
                     for h in (z[::-1] if i%2 and name=="alternating" else z)])


def records(cache, native):
    folder = cache/fingerprint([Path(__file__),ROOT/"src/acquisition.py",ROOT/"src/dwell_sweep.py",
                   *(ROOT/"TipVoxel"/n for n in ("TipVoxel_API.py","probe_dynamics.py","TipVoxel_1_1.py"))])
    folder.mkdir(exist_ok=True)
    for budget in BUDGETS:
        axes,dwell = design(budget,16,native)
        for name in ROUTES:
            positions = route(axes,name)
            path = folder/f"{budget}-{name}.npy"
            if not path.exists():
                with Simulator(DATA) as sim:
                    reader = copy(sim._reader)
                    reader.h5 = {k:np.load(cache/(k+".npy"),mmap_mode="r")
                                 for k in ("FrequencyShift","Current")}
                    sim._reader.point = reader.point
                    sim.reset(axes[1][0],axes[0][0],axes[2][-1])
                    rows = []
                    for y,x,z in positions:
                        r = sim.measure(x,y,z,dwell)
                        rows.append((y,x,z,r.frequency_shift_hz,r.current_na,r.time_s))
                    reader.h5.clear()
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp,rows)
                tmp.replace(path)
            rows = np.load(path)
            np.testing.assert_array_equal(positions,rows[:,:3])
            np.testing.assert_allclose(rows[:,5],np.arange(1,1025)*dwell,rtol=1e-10)
            if not np.isfinite(rows).all():
                raise ValueError("Nonfinite scan")
            yield budget,name,axes,rows


if __name__=="__main__":
    cache,native,_ = build()
    for b,n,_,r in records(cache,native):
        print(b,n,r.shape,r[-1,-1],flush=True)
