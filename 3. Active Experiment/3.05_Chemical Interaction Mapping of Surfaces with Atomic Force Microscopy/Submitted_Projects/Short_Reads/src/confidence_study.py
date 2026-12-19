"""Split conformal bands for complete energy profiles, using offline references."""
import csv
import math
import h5py
import numpy as np
from scipy.sparse import kron
from scipy.special import i1e

from classic1024 import ROOT, DATA, layout, fingerprint
from compare_interp import interpolate
from physics import invert
from run_experiment import MEV
from score1024 import basis


def _errors(pred, truth):
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    if pred.ndim != 2 or pred.shape != truth.shape or not pred.size:
        raise ValueError("Expected matching nonempty (profile, height) arrays")
    err = abs(pred - truth)
    if not np.isfinite(err).all():
        raise ValueError("Non-finite residual")
    return err


def calibrate(pred, truth, alpha=.05):
    """Absolute-error half-width. Exchangeability required for marginal validity."""
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    scores = _errors(pred, truth).max(axis=1)
    k = math.ceil((len(scores)+1)*(1-alpha))
    if k > len(scores):
        raise ValueError("Insufficient profiles for a finite band")
    return float(np.partition(scores,k-1)[k-1])


def evaluate(pred, truth, radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Expected a finite nonnegative radius")
    covered = _errors(pred,truth) <= radius
    return dict(profile_coverage=float(covered.all(axis=1).mean()),
                point_coverage=float(covered.mean()), width=2*radius)


def split_xy():
    # Four-pixel stride. Discard outer rows and columns and any bilinear
    # support of one of the 8x8 sampling locations.
    idx = np.arange(2,200,4)
    anchors = np.linspace(0,199,8)
    idx = idx[np.min(abs(idx[:,None]-anchors),axis=1)>1]
    y,x = np.meshgrid(idx,idx,indexing="ij")
    # Partition 10x10 tiles; leave a 2 pixel guard on either side.
    inside = ((y%20>=2)&(y%20<18)&(x%20>=2)&(x%20<18))
    test_tiles = np.random.default_rng(42).permutation(100)[:50]
    test = np.isin((y//20)*10+x//20,test_tiles)
    return idx, (inside & ~test).ravel(), (inside & test).ravel()


def summarize(label, pred, truth, cal, test):
    for level in (.9,.95):
        half = calibrate(pred[cal],truth[cal],1-level)
        yield dict(case=label,nominal=level,n_cal=len(pred[cal]),n_test=len(pred[test]),
                   **evaluate(pred[test],truth[test],half))


def synthetic():
    rng = np.random.default_rng(2026)
    z = np.linspace(0,30e-10,3001)
    f0,A,k = 28520.,40e-12,2080.
    length = rng.uniform(.5,2,(1024,1))*1e-10
    force = -rng.uniform(50,150,(1024,1))*1e-12*np.exp(-z/length)
    truth = force*length/MEV
    df = f0*force*i1e(A/length)/(k*A)+rng.normal(0,.04,force.shape)
    _,pred = invert(z,df,f0,A,k)
    yield from summarize("iid_exponential",pred/MEV,truth,slice(0,512),slice(512,None))


def experimental():
    cache = ROOT/".cache"/fingerprint([DATA,ROOT/"src/physics.py",ROOT/"src/full_reference.py"])
    folder = cache/fingerprint([ROOT/"src/acquisition.py",ROOT/"src/classic1024.py",*[
        ROOT/"TipVoxel"/k for k in ("TipVoxel_API.py","TipVoxel_1_1.py","probe_dynamics.py")]])
    rows = np.load(folder/"dynamic_8_2.npy")
    with h5py.File(DATA) as f:
        native = tuple(f[k][:].astype(float) for k in "yxz")
        a = f.attrs
        params = a["resonance_frequency"],a["oscillation_amplitude"]*1e-12,a["spring_constant"]
    idx,cal,test = split_xy()
    z = native[2]
    ref = np.load(cache/"energy_J.npy",mmap_mode="r")
    truth = ref[idx[:,None],idx].astype(float).reshape(-1,len(z))/MEV
    sample = layout(native,8,2)
    xy = kron(*(basis(s,t[idx]) for s,t in zip(sample[:2],native[:2])),format="csr")
    values = rows[np.lexsort(rows[:,[2,1,0]].T),3].reshape(64,16)
    for method in ("pchip","akima"):
        df = interpolate(sample[2],values,z,method)
        _,u = invert(z*1e-10,df,*params)
        yield from summarize("CoPc_"+method,xy@u/MEV,truth,cal,test)


if __name__=="__main__":
    out = ROOT/"reports"/"confidence"
    out.mkdir(parents=True,exist_ok=True)
    rows = [*synthetic(),*experimental()]
    with (out/"bands.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
