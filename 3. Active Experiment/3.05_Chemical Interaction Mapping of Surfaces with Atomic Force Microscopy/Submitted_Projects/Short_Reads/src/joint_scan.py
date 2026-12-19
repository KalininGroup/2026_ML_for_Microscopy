"""Stateful shared-height scans. Decisions see measured planes in canonical XY order."""
from copy import copy
from pathlib import Path
import numpy as np
from acquisition import Simulator, plan
from adaptive_z import scan
from dwell_sweep import design, BUDGETS, HEIGHTS
from full_reference import build, fingerprint
from run_experiment import ROOT, DATA


def current_step(current_na, remaining, slots, low=0.05, high=2.2, scale_pa=1.0):
    """Shared descent in Å. Reserve room for every remaining plane and the endpoint."""
    peak = 1000 * np.max(np.abs(current_na))
    if not np.isfinite(peak) or slots < 1 or not 0 < low <= high or scale_pa <= 0:
        raise ValueError("Invalid current or descent parameters")
    if not slots*low-1e-10 <= remaining <= slots*high+1e-10:
        raise ValueError("Infeasible descent budget")
    proposed = low + (high-low)/(1 + peak/scale_pa)
    return np.clip(proposed, max(low, remaining-(slots-1)*high),
                   min(high, remaining-(slots-1)*low))


def collect(cache, native, budget, nz, policy="adaptive"):
    axes, dwell = design(budget,nz,native)
    version = fingerprint([Path(__file__),ROOT/"src/adaptive_z.py",ROOT/"src/acquisition.py",
                           ROOT/"src/dwell_sweep.py",*(ROOT/"TipVoxel"/name for name in
                           ("TipVoxel_API.py","probe_dynamics.py","TipVoxel_1_1.py"))])
    directory = cache/version
    directory.mkdir(exist_ok=True)
    file = directory/f"{policy}_{budget}_{nz}.npy"
    if not file.exists():
        route = plan((*axes[:2],[0]))[:,:2]
        history = []
        with Simulator(DATA) as sim:
            mapped = copy(sim._reader)
            mapped.h5 = {k: np.load(cache/(k+".npy"), mmap_mode="r")
                         for k in ("FrequencyShift","Current")}
            sim._reader.point = mapped.point
            sim.reset(axes[1][0],axes[0][0],axes[2][-1])

            def measure(z):
                path = route if len(history)%2==0 else route[::-1]
                rows = []
                for y,x in path:
                    r = sim.measure(x,y,z,dwell)
                    rows.append([y,x,z,r.frequency_shift_hz,r.current_na,r.time_s])
                rows = np.asarray(rows)
                history.append(rows)
                return rows[np.lexsort((rows[:,1],rows[:,0])),3]

            if policy == "current":
                bottom, z = axes[-1][[0,-1]]
                for slots in range(nz-1, 0, -1):
                    measure(z)
                    z -= current_step(history[-1][:,4], z-bottom, slots)
                measure(bottom)
            else:
                scan(measure,axes[-1][[0,-1]],nz,policy)
            mapped.h5.clear()
        tmp = file.with_suffix(".tmp.npy")
        np.save(tmp,np.vstack(history))
        tmp.replace(file)
    rows = np.load(file)
    if rows.shape!=(64*nz,6) or not np.isclose(rows[-1,-1],budget):
        raise ValueError("Invalid dynamic scan")
    return rows


if __name__=="__main__":
    cache,native,_ = build()
    for budget in BUDGETS:
        for nz in HEIGHTS:
            print(budget,nz,collect(cache,native,budget,nz)[-1,-1],flush=True)
