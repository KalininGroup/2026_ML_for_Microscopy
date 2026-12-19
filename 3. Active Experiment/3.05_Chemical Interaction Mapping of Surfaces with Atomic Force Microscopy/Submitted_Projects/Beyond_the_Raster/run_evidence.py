"""Post hoc analyses of frozen 15 s scans. Never run inside the acquisition loop."""
from hashlib import sha256
import json

import run  # Source path and BLAS settings before NumPy.
import h5py
import numpy as np
from scipy.interpolate import CubicSpline

from afm.decision import N_LOCAL, N_NEAR, region_weights, select_local
from afm.decision_report import read_log
from afm.experiment import protocol
from afm.physics import weights
from afm.policy import COUNTS, Policy
from afm.reconstruct import DECAY, LEVELS, SIGMA, equilibrium, plane_gp, reconstruct, transform
from afm.reference import grid
from afm.setup import REAL, RESULTS, instrument, save_json, verify


SITES = {"Center": (10, 10), "Annulus": (12, 10), "Corner": (2, 2)}
# Offsets move both masks together. No scan is repeated or re-registered.
OFFSETS = [(0., 0.)]+[(a*d, b*d) for d in (.1, .3, .5)
                      for a,b in [(1,0), (-1,0), (0,1), (0,-1)]]


def means_difference(field, xy, offset=(0, 0)):
    r = np.linalg.norm(xy-(np.array(offset)+9.95), axis=1)
    return field[r <= 1].mean(0) - field[(r > 1) & (r <= 3)].mean(0)


def logged_trials(decision, p):
    """Reject stale trajectories even when the names and budgets match."""
    for t in decision["trials"]:
        log = read_log(t["method"], t["seed"], p, decision["protocol"])
        coords = np.array([(r.x, r.y, r.z) for r in log], dtype="<f8")
        if sha256(coords.tobytes()).hexdigest() != t["xyz_sha256"]:
            raise ValueError("Regional schedule differs from the scored trial")
        yield t, log


def explain(log, probe, p, trial):
    """Replay the planning calculation with each 100/200-reading prefix alone.

    General sites come from the independent fixed policy, NOT the later log.
    Compare with the actually commanded XY points only after making each plan.
    """
    xy = grid(p)
    policy = Policy("fixed", probe, p)
    coeff = transform(probe, (0,))[0].copy()
    coeff[4] += coeff @ DECAY
    for j in range(N_NEAR):
        for _ in range(COUNTS[j] - N_LOCAL):
            policy.choose(j)
    plans = []
    for n in (100, 200):
        history = log[:n]
        gap = region_weights(xy)[:2] @ reconstruct(history, xy, [0], probe)["total"][0]
        df = equilibrium(history, probe)
        xyz = np.array([(r.x, r.y, r.z) for r in history])
        archived = trial["curve"][n//100-1]["gaps"]
        np.testing.assert_allclose(gap*1000, [archived["ring"], archived["corners"]], atol=1e-8)
        for j in range(N_NEAR):
            sel = xyz[:, 2] == LEVELS[j]
            paid = xyz[sel, :2]
            general = np.array([policy.choose(j) for _ in range(COUNTS[j]-N_LOCAL)])
            power = max(SIGMA**2, np.var(df[sel], ddof=1)-SIGMA**2)
            trace = []
            chosen = select_local(tuple(p["xy_A"]), j, np.vstack([paid, general]),
                                  power, gap, coeff[j], trace=trace)
            # Only the following assertion reads the later commands.
            actual = [(r.x, r.y) for r in log[n:n+100] if r.z == LEVELS[j]]
            np.testing.assert_allclose(np.vstack([general, chosen]), actual, atol=1e-10, rtol=0)
            if trial["seed"] == 2001:
                steps = [dict(candidates=np.column_stack((pts, score)).tolist(), best=best)
                         for pts,score,best in trace]
                plans.append(dict(after=n, height=float(LEVELS[j]), gap_meV=float(gap[0]*1000),
                                  paid=paid.tolist(), general=general.tolist(), steps=steps))
    return plans


def spectroscopy(f, probe, logs, xy):
    """Three individual traces, not averages over the decision masks."""
    sites = np.array(list(SITES.values()))
    ix, iy = np.rint(sites.T*10).astype(int)
    z = f["z"][:]
    np.testing.assert_allclose(f["x"][:][ix], sites[:,0])
    np.testing.assert_allclose(f["y"][:][iy], sites[:,1])
    idx = np.r_[np.arange(0, 601, 5), np.arange(625, 3000, 25)]
    heights = z[idx]
    df, current = [np.stack([f[key][y,x,:] for x,y in zip(ix,iy)]).astype(float)
                   for key in ("FrequencyShift","Current")]
    dense = dict(df=df[:,idx], current=current[:,idx]*1000)
    mesh = np.linspace(0, 30, 1501)
    basis = CubicSpline(LEVELS, np.eye(len(LEVELS)), bc_type="natural")
    ops = dict(df=basis(heights))
    for key, force in [("force",True),("energy",False)]:
        # 1 nN = 1,000 pN; 1 eV = 1,000 meV.
        dense[key] = 1000*(df @ weights(z, heights, probe, force=force).T)
        ops[key] = 1000*weights(mesh, heights, probe, force=force) @ basis(mesh)
    out = dict(z=heights.tolist(), sites=SITES, units=dict(df="Hz",current="pA",force="pN",energy="meV"),
               dense={k:v.tolist() for k,v in dense.items()})
    for method in ("fixed", "active"):
        samples = []
        for t,log in logs:
            if t["method"] != method:
                continue
            data = equilibrium(log, probe)
            xyz = np.array([(r.x,r.y,r.z) for r in log])
            knots = []
            for level in LEVELS:
                sel = xyz[:,2] == level
                values = plane_gp(xyz[sel,:2], data[sel], np.vstack([xy,sites]),
                                  level, pool=level>3.2)[0]
                knots.append(values)
            knots = np.stack(knots)
            knots += DECAY[:,None]*(knots[4]-knots[4,:len(xy)].mean())
            # The continuation is centered on the scoring grid, not three arbitrary sites.
            pred = ops["energy"][0] @ knots[:,:len(xy)]
            expected = t["curve"][-1]["gaps"]["ring"]
            np.testing.assert_allclose(means_difference(pred,xy), expected, atol=1e-8)
            samples.append(knots[:,-len(sites):])
        avg = np.mean(samples,axis=0)
        out[method] = {k:(op @ avg).T.tolist() for k,op in ops.items()}
    return out

def grid_check(f, probe, logs, xy):
    # Only a 10 Å crop is needed; all shifted masks are at least 1.4 Å inside.
    z = f["z"][:]
    x,y = (f[key][50:151] for key in ("x","y"))
    stored = np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    tile = f["FrequencyShift"][50:151,50:151,:]
    points = np.rint(xy*10).astype(int)-50
    mask = ((points>=0)&(points<=100)).all(axis=1)
    i,j = points[mask].T
    np.testing.assert_allclose(xy[mask], np.column_stack((x[i],y[j])))
    grids = {"score":(xy[mask],tile[j,i]), "file":(stored,tile.reshape(-1,len(z)))}
    # Integrate with a variable upper bound and a FIXED lower bound of zero.
    cutoffs = np.r_[np.arange(1,501,2), np.arange(500,3001,10)]
    prefix = [1000*weights(z[:k+1],[0],probe)[0] for k in cutoffs]
    out = dict(offsets=OFFSETS, upper_A=z[cutoffs].tolist(),
               note="Post hoc masks, not new scans. Offset axes are dx,dy in Å. Center minus annulus at z=0.")
    for key,(sites,field) in grids.items():
        field = field.astype(float)
        full = field @ prefix[-1]
        delta = means_difference(field,sites)
        refs = np.array([means_difference(full,sites,d) for d in OFFSETS])
        acc = np.array([wt @ delta[:len(wt)] for wt in prefix])
        np.testing.assert_allclose(acc[-1],refs[0],atol=1e-9)
        methods = {}
        for method in sorted({t["method"] for t,_ in logs}):
            trials = [(t,log) for t,log in logs if t["method"]==method]
            by_n = {}
            for n in (200,300):
                # Changing the set of predicted points adds at most a common
                # offset to U from the continuation; that cancels in each gap.
                fields = np.stack([reconstruct(log[:n],sites,[0],probe)["total"][0]*1000
                                   for t,log in trials],axis=1)
                vals = np.array([means_difference(fields,sites,d) for d in OFFSETS])
                if key=="score":
                    np.testing.assert_allclose(vals[0], [t["curve"][n//100-1]["gaps"]["ring"]
                                                        for t,log in trials],atol=1e-8)
                by_n[str(n)] = dict(mean=vals.mean(1).tolist(),
                                    mae=np.abs(vals-refs[:,None]).mean(1).tolist(),
                                    agrees=(vals*refs[:,None]>0).sum(1).tolist())
            methods[method] = by_n
        out[key] = dict(reference=refs.tolist(), integral=acc.tolist(),
                        delta_Hz=delta[:501].tolist(), methods=methods)
    return out


def main():
    verify()
    probe = instrument(REAL)
    p = protocol()
    xy = grid(p)
    d = json.loads((RESULTS/"decision.json").read_text(encoding="utf-8"))
    logs = list(logged_trials(d,p))
    plans = []
    for t,log in logs:
        if t["method"]=="active":
            plans.extend(explain(log,probe,p,t))
    if len(plans)!=12 or len(logs)!=48:
        raise ValueError("Incomplete replay")
    with h5py.File(REAL,"r") as f:
        spectra = spectroscopy(f,probe,logs,xy)
        audit = grid_check(f,probe,logs,xy)
    np.testing.assert_allclose(audit["score"]["reference"][0],d["reference_meV"]["ring"])
    save_json(RESULTS/"evidence.json",dict(spectra=spectra, audit=audit, seed=2001, plans=plans))
    print("Verified 576 feedback selections. Dense gaps, scoring and stored grids (meV):",
          audit["score"]["reference"][0],audit["file"]["reference"][0])


if __name__=="__main__":
    main()
