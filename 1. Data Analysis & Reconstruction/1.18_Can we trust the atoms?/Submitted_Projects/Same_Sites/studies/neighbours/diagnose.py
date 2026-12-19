"""Only after ranking. Distinguish missing support from a change of nearest neighbour."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *

def inspect(x,e,y,match):
    # match maps each labelled site to a detection, or -1. No ties broken here.
    n=len(e)
    det=np.full(len(x),-1,dtype=int)
    keep=np.flatnonzero(match>=0)
    assert len(np.unique(match[keep]))==len(keep)
    det[match[keep]]=keep
    a=det[e]
    sites=(a>=0).all(1)
    # Geometric support of two endpoints among all possible assignments.
    ds,js=cKDTree(y).query(x,k=2)
    d=ds[e,0]
    no_ref=d.max(1)>2
    shared=(js[e[:,0],0]==js[e[:,1],0]) & (ds[e,1].min(1)>2) & ~no_ref
    assert not np.any((shared|no_ref)&sites)
    both=~no_ref&~shared&~sites
    # min distance excess for the undirected pair to enter the reference graph
    excess=np.full(n,np.nan)
    reduced=np.full(n,np.nan)
    excess[sites]=-margin(y,a[sites])
    # Ignore all references without a matched raw detection. Hold positions fixed.
    remap=np.full(len(y),-1,dtype=int)
    remap[keep]=np.arange(len(keep))
    reduced[sites]=-margin(y[keep],remap[a[sites]])
    assert np.all(reduced[sites]<=excess[sites]+1e-10)
    # For diagnostic counts treat exact ties as in the original code.
    nonnn=sites&(excess>0)
    hidden=nonnn&(reduced<=0)
    flip=nonnn&(reduced>0)
    assert np.array_equal(nonnn,hidden|flip)
    rho=np.full(n,np.nan)
    nn=cKDTree(y).query(y,k=2)[0][:,1]
    normal=nn[a[sites]].max(1)
    rho[sites]=np.divide(length(y,a[sites]),normal,out=np.full(normal.shape,np.inf),where=normal>0)
    # Zoom in on the worst unmatched endpoint of each rejected proposal.
    scale=np.full(n,np.nan)
    occupied=np.zeros(n,bool)
    if len(y):
        f=np.flatnonzero(~sites)
        missing=np.where(a[f]<0,d[f],-np.inf).argmax(1)
        z=e[f,missing]
        target=js[z,0]
        nearest=nn[target]
        valid=np.isfinite(nearest)&(nearest>0)
        scale[f[valid]]=ds[z[valid],0]/nearest[valid]
        occupied[f]=match[target]>=0
    return dict(rho=rho,scale=scale,occupied=occupied,empty=no_ref,collision=shared,alternative=both,sites=sites,hidden=hidden,
                flip=flip,excess=excess,reduced=reduced,distance=d.max(1),ids=a)
