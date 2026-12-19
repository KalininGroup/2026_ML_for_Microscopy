"""P2. A policy sees only the current plane history and previous signal map."""
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

from fixed_routes import DATA, ROOT, Simulator, design, build, BUDGETS, fingerprint
from gp_xy import predict
from joint_validation import split

POLICIES = ("fusion", "signal", "variance", "mixed", "transfer", "random")
JOBS = [(b,p,s) for p in POLICIES for s in (range(5) if p=="random" else [0]) for b in BUDGETS]


def grid(axes):
    return np.stack(np.meshgrid(*axes,indexing="ij"),-1).reshape(-1,2)


def domain(native):
    idx = np.arange(2,200,5)
    allowed = np.ones((200,200),bool)
    i,j = np.where(np.logical_or.reduce(split(idx)))
    for a in (-1,0,1):
        for b in (-1,0,1):
            allowed[idx[i]+a,idx[j]+b] = False
    anchor = np.array([0,65,134,199])
    points = grid([axis[anchor] for axis in native[:2]]).reshape(4,4,2)
    points[1::2] = points[1::2,::-1].copy()
    assert allowed[np.ix_(anchor,anchor)].all()
    return grid(native[:2])[allowed.ravel()],points.reshape(-1,2)


def norm(a):
    return np.clip(a/max(1e-12,np.percentile(a,95)),0,1)


def features(history,axes,current):
    xy = history[:,:2]
    values = history[:,3:4]
    if current:
        values = np.column_stack([values,np.log(np.maximum(abs(history[:,4]),1e-15))])
    mean,sd,_ = predict(xy,values,grid(axes),"iso")
    def edge(v):
        image = v.reshape(len(axes[0]),-1)
        return norm(np.hypot(*np.gradient(image,*axes)).ravel())
    grad = edge(mean[:,0])
    border = ((xy==xy.min(0))|(xy==xy.max(0))).any(1)
    residual = norm(abs(mean[:,0]-np.median(values[border,0])))
    return np.column_stack([grad,residual,edge(mean[:,1]) if current else grad*0,norm(sd[:,0])])


def choose(history,candidates,axes,policy,rng,prior):
    if policy not in POLICIES:
        raise ValueError(policy)
    current = policy in ("fusion","transfer") and history[0,2]<=5 and np.ptp(abs(history[:,4]))>1e-15
    if policy=="random":
        f = np.zeros((len(candidates),4))
    else:
        maps = features(history,axes,current)
        if policy=="transfer" and prior is not None:
            maps[:,:2] = .75*maps[:,:2]+.25*prior[:,:2]
        f = RegularGridInterpolator(axes,maps.reshape(len(axes[0]),-1,4))(candidates)
    grad,res,edge,sd = f.T
    pitch = np.ptp(history[:,:2],axis=0).min()/7
    d = cdist(candidates,history[:,:2]).min(1)/pitch
    signal = .65*grad+.35*res
    if current:
        signal = .65*signal+.35*edge
    selected = []
    for _ in range(8):
        if policy=="random":
            score = rng.random(len(d))
        elif policy=="variance":
            score = sd.copy()
        elif policy=="mixed":
            score = .5*(sd+grad)
        else:
            score = (.25+.75*signal)*np.minimum(d,1.5)
        score[d<.50] = -np.inf
        k = score.argmax()
        if not np.isfinite(score[k]):
            raise ValueError("no feasible action")
        selected.append([*candidates[k],score[k],*f[k],d[k]])
        d = np.minimum(d,cdist(candidates,candidates[k:k+1])[:,0]/pitch)
    return np.array(selected)


def scan(native,budget,policy,seed,measure):
    axes,dwell = design(budget,16,native)
    candidates,anchors = domain(native)
    mesh = tuple(np.linspace(a[0],a[-1],51) for a in axes[:2])
    rng = np.random.default_rng(seed)
    rows,prior,decision = [],None,0.
    for z in axes[2][::-1]:
        start = len(rows)
        for batch in range(7):
            t = perf_counter()
            actions = (np.column_stack([anchors,np.zeros((16,6))]) if not batch else
                       choose(np.array(rows[start:]),candidates,mesh,policy,rng,prior))
            decision += perf_counter()-t
            for y,x,*info in actions:
                r = measure(x,y,z,dwell)
                rows.append([y,x,z,r.frequency_shift_hz,r.current_na,r.time_s,batch,*info])
        if policy=="transfer":
            t = perf_counter()
            prior = features(np.array(rows[start:]),mesh,False)
            decision += perf_counter()-t
    rows = np.array(rows)
    np.testing.assert_allclose(rows[:,5],np.arange(1,1025)*dwell)
    if not np.isfinite(rows).all() or len(np.unique(rows[:,:3],axis=0))!=1024:
        raise ValueError("invalid scan")
    return rows,decision


def folder(cache):
    return cache/fingerprint([ROOT/n for n in ("src/active_xy.py","src/gp_xy.py","src/joint_validation.py",
        "src/dwell_sweep.py","TipVoxel/TipVoxel_API.py","TipVoxel/probe_dynamics.py","TipVoxel/TipVoxel_1_1.py")])


def run(args):
    cache,native,path,job = args
    budget,policy,seed = job
    if path.exists():
        return
    t = perf_counter()
    with Simulator(DATA) as sim:
        reader = copy(sim._reader)
        reader.h5 = {k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("FrequencyShift","Current")}
        sim._reader.point = reader.point
        sim.reset(native[1][0],native[0][0],native[2][-1])
        rows,decision = scan(native,budget,policy,seed,sim.measure)
        reader.h5.clear()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,rows=rows,decision=decision,wall=perf_counter()-t)
    tmp.replace(path)
    print(job,round(perf_counter()-t,1),flush=True)


def logpath(root,job):
    return root/("%s-%s-%s.npz"%job)


if __name__=="__main__":
    cache,native,_ = build()
    root = folder(cache)
    root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(run,[(cache,native,logpath(root,j),j) for j in JOBS]))
