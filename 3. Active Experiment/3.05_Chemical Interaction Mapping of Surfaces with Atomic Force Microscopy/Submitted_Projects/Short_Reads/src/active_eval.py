"""P3 paired evaluation. Only this module accesses reference targets."""
import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator

from active_xy import grid, folder, logpath, JOBS, ROOT, build, predict, split
from fixed_routes import records
from gp_replay import invert, MEV, rms, calibrate, evaluate
from separation_study import separate

OUT = ROOT/"reports"/"active"


def write(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def reconstruct(rows,q,method):
    fields = []
    for plane in rows.reshape(16,64,-1)[::-1]:
        a = plane[np.lexsort((plane[:,1],plane[:,0]))]
        xy,v = a[:,:2],a[:,3]
        if method=="triangle":
            fields.append(LinearNDInterpolator(xy,v)(q))
        elif method=="iso":
            fields.append(predict(xy,v[:,None],q,"iso")[0][:,0])
        else:
            raise ValueError(method)
    mean = np.stack(fields,axis=1)
    if not np.isfinite(mean).all():
        raise ValueError("invalid reconstruction")
    return mean


def score(args):
    cache,native,params,job,regular,full = args
    budget,policy,seed = job
    if regular is None:
        with np.load(logpath(folder(cache),job)) as data:
            rows = data["rows"]
            decision,wall = float(data["decision"]),float(data["wall"])
    else:
        rows,decision,wall = regular,0.,""
    idx = np.arange(2,200,5)
    val,cal,test = split(idx)
    z = native[2]
    q = grid(native[:2]) if full else grid([axis[idx] for axis in native[:2]])
    refs = [np.load(cache/(key+".npy"),mmap_mode="r").reshape(40000,-1)
            for key in ("FrequencyShift","force_N","energy_J")]
    ids = (idx[:,None]*200+idx[None,:]).ravel()
    results = []
    for method in ("triangle","iso"):
        t = perf_counter()
        mean = reconstruct(rows,q,method)
        heights = rows[::64,2][::-1]
        sums = np.zeros(4)
        energy = []
        for i in range(0,len(q),256):
            sl = slice(i,i+256)
            df = PchipInterpolator(heights,mean[sl],axis=1)(z)
            force,u = invert(z*1e-10,df,*params)
            if full:
                use,ref = slice(None),sl
            else:
                use = test.ravel()[sl]
                ref = ids[sl][use]
                energy.append(u/MEV)
            delta = df[use]-refs[0][ref]
            sums += [np.sum(a*a) for a in (delta,delta[:,z<=5],
                     (force[use]-refs[1][ref])*1e12,(u[use]-refs[2][ref])/MEV)]
        errors = np.sqrt(sums/(len(q) if full else test.sum())/[len(z),(z<=5).sum(),len(z),len(z)])
        result = dict(budget_s=budget,policy=policy,seed=seed,method=method,
                      df_Hz=errors[0],near_Hz=errors[1],force_pN=errors[2],energy_meV=errors[3])
        if not full:
            pred = np.vstack(energy).reshape(40,40,-1)
            truth = refs[2][ids].reshape(pred.shape).astype(float)/MEV
            radius = calibrate(pred[cal],truth[cal])
            local,target = (separate(a,"perimeter")[0] for a in (pred,truth))
            result.update(validation_meV=rms(pred[val]-truth[val]),local_meV=rms(local[test]-target[test]),
                          **evaluate(pred[test],truth[test],radius),
                          xy_A=np.linalg.norm(np.diff(rows[:,:2],axis=0),axis=1).sum(),
                          decision_s=decision,scan_wall_s=wall,eval_s=perf_counter()-t)
        results.append(result)
    print(job,full,flush=True)
    return results


def main():
    cache,native,params = build()
    regular = {b:r for b,n,_,r in records(cache,native) if n=="planes"}
    jobs = [(b,"grid",0) for b in regular]+JOBS
    with ProcessPoolExecutor(3) as pool:
        for full in (False,True):
            args = [(cache,native,params,j,regular[j[0]] if j[1]=="grid" else None,full)
                    for j in jobs if not full or (j[0]==25.6 and j[1] in ("grid","fusion"))]
            rows = [r for group in pool.map(score,args) for r in group]
            write("full25.csv" if full else "paired.csv",rows)
            if not full:
                summary = []
                for b in regular:
                    for method in ("triangle","iso"):
                        subset = [r for r in rows if r["budget_s"]==b and r["method"]==method and r["policy"]=="random"]
                        scores = [r["energy_meV"] for r in subset]
                        summary.append(dict(budget_s=b,method=method,mean_meV=np.mean(scores),sd_meV=np.std(scores,ddof=1)))
                write("random.csv",summary)


if __name__=="__main__":
    main()
