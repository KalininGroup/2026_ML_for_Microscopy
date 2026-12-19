"""P5: budgeted Z settling and XY density sweep, no reference access in scan."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import math
from pathlib import Path
import numpy as np
from transient import Corrected, Simulator, DATA, build, fingerprint, plan, ROOT
from dwell_sweep import design

SHAPES = [(8,8),(8,16),(16,8),(16,16),(16,32),(32,16),(32,32)]
TOL = .001
OUT = ROOT/"reports"/"density"


def schedule(heights, tau, sites, budget, tol):
    """Plan waits from commanded steps and predicted stage state, in seconds."""
    if budget <= 0 or sites <= 0 or tau <= 0 or tol < 0:
        raise ValueError("invalid schedule")
    # For monotone Z, add the previous error bound to the new step.
    waits = np.zeros(len(heights))
    if tol:
        waits[1:] = tau*np.log1p(abs(np.diff(heights))/tol)
    dwell = (budget-waits.sum())/(sites*len(heights))
    if dwell <= 0:
        raise ValueError("budget cannot cover settling")
    return waits,dwell


def scan(sim, axes, seconds, tol):
    positions = plan(axes)
    n = len(positions)//len(axes[2])
    waits,dwell = schedule(axes[2][::-1],sim.get_settings().z_settling_tau_s,n,seconds,tol)
    y,x,z = positions[0]
    sim.reset(x,y,z)
    corrected = Corrected(sim)
    values = []
    for i,(y,x,z) in enumerate(positions):
        if i%n==0 and waits[i//n]:
            corrected.previous = sim.measure(x,y,z,waits[i//n])
        r = corrected(x,y,z,dwell)
        values.append([y,x,z,r.frequency_shift_hz,corrected.raw[-1],r.time_s])
    np.testing.assert_allclose(values[-1][-1],seconds,rtol=1e-10)
    assert sim.measurement_count == 3*len(values)+np.count_nonzero(waits)
    return dict(rows=np.array(values),wait=waits.sum(),dwell=dwell,calls=sim.measurement_count)


def jobs(cache):
    root = cache/fingerprint([Path(__file__),ROOT/"src/transient.py",ROOT/"src/acquisition.py",
                              ROOT/"src/dwell_sweep.py",ROOT/"TipVoxel/probe_dynamics.py",
                              ROOT/"TipVoxel/TipVoxel_API.py",ROOT/"TipVoxel/TipVoxel_1_1.py"])
    root.mkdir(exist_ok=True)
    return [(root/f"{ny}-{nx}-{b}-{t}.npz",ny,nx,b,t)
            for ny,nx in reversed(SHAPES) for b in ([25.6,12.8] if ny==nx and ny<=16 else [25.6])
            for t in (0,TOL)]


def run(args):
    cache,native,path,ny,nx,budget,tol = args
    if path.exists():
        return
    axes = tuple(np.linspace(a[0],a[-1],n) for a,n in zip(native,(ny,nx)))
    axes += (design(budget,16,native)[0][2],)
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("FrequencyShift","Current")}
        sim._reader.point = reader.point
        data = scan(sim,axes,budget,tol)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,**data)
    tmp.replace(path)
    print(path.name,flush=True)


if __name__=="__main__":
    cache,native,_ = build()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,[(cache,native,*j) for j in jobs(cache)]))
