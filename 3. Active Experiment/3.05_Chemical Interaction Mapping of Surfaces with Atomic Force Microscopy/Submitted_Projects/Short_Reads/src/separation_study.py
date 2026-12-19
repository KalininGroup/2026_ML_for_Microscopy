"""Operational separation of lateral background and local surface contrast."""
import csv
from pathlib import Path
import numpy as np
import physics

METHODS = ("corner", "plane", "perimeter")


def separate(u, method="plane"):
    """Return local residual, background in input units on a uniform XY grid."""
    u = np.asarray(u)
    if u.ndim != 3 or min(u.shape[:2]) < 4 or not u.shape[2] or not np.isfinite(u).all():
        raise ValueError("Need finite y,x,z volume with at least 4 points per lateral axis")
    if method == "corner":
        return physics.separate(u)
    if method not in METHODS:
        raise ValueError(method)
    ny,nx = u.shape[:2]
    dy,dx = max(1,round(.075*ny)),max(1,round(.075*nx))
    y,x = np.linspace(-1,1,ny),np.linspace(-1,1,nx)
    yi = (slice(0,dy),slice(-dy,None))
    xi = (slice(0,dx),slice(-dx,None))
    patches = [(i,j) for i in yi for j in xi]
    if method == "perimeter":
        for i in yi:
            for t in (.25,.75):
                j = round(t*(nx-1)-.5*(dx-1))
                patches.append((i,slice(j,j+dx)))
        for j in xi:
            for t in (.25,.75):
                i = round(t*(ny-1)-.5*(dy-1))
                patches.append((slice(i,i+dy),j))
    design = np.array([[1,y[i].mean(),x[j].mean()] for i,j in patches])
    medians = np.array([np.median(u[i,j],axis=(0,1)) for i,j in patches])
    c,a,b = np.linalg.pinv(design)@medians
    bulk = c + y[:,None,None]*a + x[None,:,None]*b
    return u-bulk,bulk


def synthetic():
    y,x = np.mgrid[-1:1:65j,-1:1:65j]
    z = np.linspace(0,5,51)
    base = -700*np.exp(-z/7)
    local = -50*np.exp(-8*(x*x+y*y))[...,None]*np.exp(-z)
    spot = 90*np.exp(-50*((x+.94)**2+(y+.94)**2))[...,None]*np.exp(-z)
    rng = np.random.default_rng(42)
    noise = rng.normal(0,.6,local.shape)
    for case,shape,apex in [
        ("flat",0*x,local),("tilt",12*x-6*y,local),
        ("curved",9*(x*x+y*y),local),("corner_spot",12*x-6*y,local+spot)]:
        bulk = base+shape[...,None]*np.exp(-z/4)
        yield case,apex+bulk+noise,apex,bulk


def edge_mask(ny,nx):
    y,x = np.abs(np.mgrid[-1:1:complex(0,ny),-1:1:complex(0,nx)])
    return ((y>.90)&(x<.18))|((x>.90)&(y<.18))


def main():
    from full_reference import fingerprint
    from run_experiment import ROOT,DATA,MEV
    out = ROOT/"reports"/"separation"
    out.mkdir(exist_ok=True,parents=True)
    with (out/"synthetic.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["case","method","apex_rmse_meV","bulk_rmse_meV"])
        for case,u,a,b in synthetic():
            for method in METHODS:
                ap,bg = separate(u,method)
                w.writerow([case,method,np.mean((ap-a)**2)**.5,np.mean((bg-b)**2)**.5])
    key = fingerprint([DATA,ROOT/"src/physics.py",ROOT/"src/full_reference.py"])
    u = np.load(ROOT/".cache"/key/"energy_J.npy",mmap_mode="r")
    mask = edge_mask(*u.shape[:2])
    sums = np.zeros((len(METHODS),3))
    for start in range(0,u.shape[2],64):
        v = u[:,:,start:start+64].astype(float)/MEV
        ref = separate(v,"corner")[0]
        for i,method in enumerate(METHODS):
            a,b = separate(v,method)
            sums[i] += [np.sum(a[mask]**2),np.sum((a-ref)**2),np.sum(a**2)]
    with (out/"copc.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["method","edge_residual_rms_meV","change_from_corner_rms_meV","local_rms_meV"])
        for method,stats in zip(METHODS,sums):
            w.writerow([method,*np.sqrt(stats/[mask.sum()*u.shape[2],u.size,u.size])])


if __name__=="__main__":
    main()
