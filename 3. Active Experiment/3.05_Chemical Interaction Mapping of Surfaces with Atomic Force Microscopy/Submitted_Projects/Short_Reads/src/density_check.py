"""Secondary evaluation away from all tested grids and the P3 evaluation lattice."""
import csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from active_eval import grid, invert, MEV
from gp_xy import predict
from density_scan import build, jobs, OUT, SHAPES


def secondary():
    ij = grid([np.arange(200)]*2)
    keep = ~((ij%5==2).all(1))
    for shape in SHAPES:
        xy = grid([np.linspace(0,199,n) for n in shape])
        keep &= cKDTree(xy).query(ij,p=np.inf)[0]>1
    return np.random.default_rng(217).permutation(ij[keep])[:2048]


if __name__=="__main__":
    cache,native,params = build()
    ij = secondary()
    q = np.column_stack([a[i] for a,i in zip(native,ij.T)])
    z = native[2]
    truth = np.load(cache/"energy_J.npy",mmap_mode="r")[tuple(ij.T)].astype(float)/MEV
    rows = []
    for path,ny,nx,b,tol in jobs(cache):
        if not tol and (ny,nx)!=(8,8):
            continue
        with np.load(path) as data:
            a = data["rows"]
        a = a[np.lexsort((a[:,2],a[:,1],a[:,0]))].reshape(-1,16,6)
        col = 3 if tol else 4
        m = predict(a[:,0,:2],a[:,:,col],q,"iso")[0]
        ss = 0.
        for start in range(0,len(ij),256):
            sl = slice(start,start+256)
            f = PchipInterpolator(a[0,:,2],m[sl],axis=1)(z)
            u = invert(z*1e-10,f,*params)[1]/MEV
            ss += np.sum((u-truth[sl])**2)
        rows.append([b,ny,nx,"settled_inverse" if tol else "raw",np.sqrt(ss/truth.size)])
        print(rows[-1],flush=True)
    with (OUT/"secondary.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seconds","ny","nx","mode","energy_meV"])
        writer.writerows(rows)
