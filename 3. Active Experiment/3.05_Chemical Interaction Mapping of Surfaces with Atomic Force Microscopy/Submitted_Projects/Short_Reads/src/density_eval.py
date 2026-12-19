"""Offline comparison of raw and inverse estimates at identical acquisition cost."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.spatial import cKDTree
from active_eval import grid, split, invert, MEV, rms
from gp_xy import predict
from density_scan import OUT, SHAPES, build, jobs


def queries(native):
    ids = np.arange(2,200,5)
    test = split(ids)[2]
    ij = grid([ids,ids])[test.ravel()]
    q = grid([a[ids] for a in native[:2]])[test.ravel()]
    keep = np.ones(len(q),bool)
    for shape in SHAPES:
        xy = grid([np.linspace(0,199,n) for n in shape])
        keep &= cKDTree(xy).query(ij,p=np.inf)[0]>1
    return ij,q,keep


def score(args):
    cache,native,params,path,ny,nx,b,tol = args
    ij,q,keep = queries(native)
    with np.load(path) as data:
        rows = data["rows"]
        meta = dict(seconds=b,ny=ny,nx=nx,sites=len(rows),tol_A=tol,
                    wait_s=float(data["wait"]),ms=1000*float(data["dwell"]),calls=int(data["calls"]))
    df = np.load(cache/"FrequencyShift.npy",mmap_mode="r")
    truth = RegularGridInterpolator(native,df,bounds_error=False,fill_value=None)(rows[:,:3])
    z = native[2]
    ref = df[tuple(ij.T)]
    energy = np.load(cache/"energy_J.npy",mmap_mode="r")[tuple(ij.T)].astype(float)/MEV
    ordered = rows[np.lexsort((rows[:,2],rows[:,1],rows[:,0]))].reshape(-1,16,6)
    xy,h = ordered[:,0,:2],ordered[0,:,2]
    np.testing.assert_array_equal(ordered[:,:,2],np.broadcast_to(h,ordered[:,:,2].shape))
    # Shared XY design allows one factorization per kernel for all 32 outputs.
    means = predict(xy,np.hstack([ordered[:,:,4],ordered[:,:,3]]),q,"iso")[0]
    result = []
    for name,col,m in zip(("raw","inverse"),(4,3),np.hsplit(means,2)):
        f = PchipInterpolator(h,m,axis=1)(z)
        u = invert(z*1e-10,f,*params)[1]/MEV
        err = (rows[:,col]-truth).reshape(16,-1)
        result.append(dict(**meta,mode=name,point_Hz=rms(err),first4_Hz=rms(err[1:,:4]),
                           near_Hz=rms((f-ref)[:,z<=5]),energy_meV=rms(u-energy),
                           common_n=int(keep.sum()),common_meV=rms((u-energy)[keep])))
    print(path.name,round(result[-1]["energy_meV"],4),flush=True)
    return result


if __name__=="__main__":
    cache,native,params = build()
    with ProcessPoolExecutor(3) as pool:
        rows = [r for group in pool.map(score,[(cache,native,params,*j) for j in reversed(jobs(cache))])
                for r in group]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
