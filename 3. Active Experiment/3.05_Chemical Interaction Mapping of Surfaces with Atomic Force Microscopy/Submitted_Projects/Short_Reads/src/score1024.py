"""Exact full-grid RMSE, streamed across XY slabs. Linear XY commutes with inversion."""
import csv
import math
import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.sparse import kron, csr_matrix
from classic1024 import OUT, GRIDS, MODES, POWERS, layout, measure, build
from physics import invert
from run_experiment import MEV


def basis(a,b):
    return csr_matrix(interp1d(a,np.eye(len(a)),axis=0)(b))


def profiles(rows,sample,native,method,params):
    y,x,z = sample
    order = np.lexsort(rows[:,[2,1,0]].T)
    v = rows[order,3].reshape(len(y)*len(x),len(z))
    target = native[2]
    if method=="linear":
        df = interp1d(z,v,axis=-1)(target)
    elif method=="pchip":
        df = PchipInterpolator(z,v,axis=-1)(target)
    else:
        raise ValueError(method)
    force,u = invert(target*1e-10,df,*params)
    return df,force,u


def score(truth,xy,values,keep,near=None):
    total = held = close = 0.
    for start in range(0,len(keep),256):
        region = slice(start,start+256)
        err = xy[region] @ values
        err -= truth[region]
        np.square(err,out=err)
        by_point = err.sum(axis=1)
        total += by_point.sum()
        held += by_point[keep[region]].sum()
        if near:
            close += err[:,:near].sum()
    result = [math.sqrt(total/truth.size),math.sqrt(held/(keep.sum()*truth.shape[1]))]
    if near:
        result.append(math.sqrt(close/(near*len(keep))))
    return result


def benchmark():
    cache,native,params = build()
    folder = measure(cache,native)
    # Hold out XY positions absent from every layout (entire z profiles).
    keep = np.ones(tuple(map(len,native[:2])),bool)
    truth = [np.load(cache/(key+".npy"),mmap_mode="r").reshape(keep.size,-1)
             for key in ("FrequencyShift","force_N","energy_J")]
    for n in GRIDS:
        sample = layout(native,n,1)
        hit = [np.isclose(a[:,None],s,rtol=0,atol=1e-8).any(axis=1)
               for a,s in zip(native[:2],sample)]
        keep[np.ix_(*hit)] = False
    print("Held-out profiles:",keep.sum(),flush=True)
    rows = []
    for n in GRIDS:
        for p in POWERS:
            sample = layout(native,n,p)
            xy = kron(*(basis(s,t) for s,t in zip(sample[:2],native[:2])),format="csr")
            for mode in MODES:
                samples = np.load(folder/f"{mode}_{n}_{p}.npy")
                for method in ("linear","pchip"):
                    pred = profiles(samples,sample,native,method,params)
                    row = dict(mode=mode,xy=n,nz=len(sample[2]),power=p,method=method,
                               samples=len(samples),dwell_s=round(samples[-1,-1],5))
                    for i,(label,scale) in enumerate(zip(("df_Hz","force_pN","energy_meV"),(1,1e12,1/MEV))):
                        scores = score(truth[i],xy,pred[i],keep.ravel(),
                                       int((native[2]<=5).sum()) if i==0 else None)
                        row[label],row["held_"+label] = (v*scale for v in scores[:2])
                        if i==0:
                            row["near_df_Hz"] = scores[2]
                    print(n,p,mode,method,round(row["energy_meV"],4),flush=True)
                    rows.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"rmse.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    benchmark()
