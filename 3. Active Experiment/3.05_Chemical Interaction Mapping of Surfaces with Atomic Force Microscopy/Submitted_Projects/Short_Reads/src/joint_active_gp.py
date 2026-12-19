"""Use a local joint XYZ posterior for the transfer component of active selection."""
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import csv
import numpy as np
from scipy.linalg import cho_solve, cholesky
from active_xy import choose, domain, grid, norm, design
from gp_xy import kernel
from transient import Corrected, Simulator, DATA, build, paths, OUT, fingerprint, ROOT
from transient_eval import score


def joint_features(planes, mesh):
    # Current partial plane and up to two completed planes. Standardize each
    # separately to let the background and contrast vary with height.
    obs = np.vstack(planes)
    xy = obs[:,:2]
    z = np.log1p(obs[:,2:3])
    v = np.concatenate([(p[:,3]-p[:,3].mean())/max(p[:,3].std(),1e-10) for p in planes])
    k = kernel(xy,xy,2.4)*kernel(z,z,.6)
    alpha = cho_solve((cholesky(k+.05*np.eye(len(v)),lower=True),True),v)
    m = kernel(grid(mesh),xy,2.4)@(alpha*kernel(z,z[-1:],.6).ravel())
    grad = norm(np.hypot(*np.gradient(m.reshape(len(mesh[0]),-1),*mesh)).ravel())
    cur = planes[-1]
    border = ((cur[:,:2]==xy.min(0))|(cur[:,:2]==xy.max(0))).any(1)
    return np.column_stack([grad,norm(abs(m-np.median(v[-len(cur):][border])))])


def online(native, ms, measure):
    axes,dwell = design(ms*1.024,16,native)
    candidates,anchors = domain(native)
    mesh = tuple(np.linspace(a[0],a[-1],51) for a in axes[:2])
    planes = []
    rng = np.random.default_rng(0)
    for z in axes[2][::-1]:
        current = []
        for batch in range(7):
            actions = anchors
            if batch:
                history = np.array(current)
                prior = joint_features(planes[-2:]+[history],mesh) if planes else None
                actions = choose(history,candidates,mesh,"transfer",rng,prior)
            for y,x,*_ in actions:
                r = measure(x,y,z,dwell)
                current.append([y,x,z,r.frequency_shift_hz,r.current_na,r.time_s])
        planes.append(np.array(current))
    return np.vstack(planes)


def trial(args):
    cache,native,params,path,ms = args
    if not path.exists():
        with Simulator(DATA) as sim:
            reader = copy(sim._reader)
            reader.h5 = {k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("FrequencyShift","Current")}
            sim._reader.point = reader.point
            sim.reset(native[1][0],native[0][0],native[2][-1])
            measure = Corrected(sim)
            rows = online(native,ms,measure)
            np.testing.assert_allclose(rows[:,5],np.arange(1,1025)*ms/1000)
            assert len(np.unique(rows[:,:3],axis=0))==1024
            reader.h5.clear()
        np.savez(path,rows=rows,raw=measure.raw)
    results = []
    for three in (False,True):
        row, = [r for r in score((cache,native,params,path,ms,"joint",three)) if r["mode"]=="corrected"]
        results.append(dict(**row,gp="3D" if three else "2D"))
    return results


if __name__=="__main__":
    c,n,p = build()
    root = paths(c)[0][0].parent/fingerprint([ROOT/"src/joint_active_gp.py"])
    root.mkdir(exist_ok=True)
    jobs = [(c,n,p,root/path.name,ms) for path,ms,policy in paths(c) if policy=="transfer"]
    with ProcessPoolExecutor(3) as pool:
        results = [r for group in pool.map(trial,jobs) for r in group]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"online.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
