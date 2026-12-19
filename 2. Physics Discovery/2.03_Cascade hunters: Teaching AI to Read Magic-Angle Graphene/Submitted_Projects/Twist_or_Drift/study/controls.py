"""Non-generative and public references for fixed-grid experiments."""
import sys
from pathlib import Path
import numpy as np
from functools import lru_cache
from cascade_hunters.baseline import Baseline,prep
from pairs import axes
from decision import nominal_pair
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.engine import poly_basis,prep_maps

@lru_cache(maxsize=6)
def reference(kind):
    v,g=axes(kind)
    if np.ptp(np.diff(v))>1.e-10:raise ValueError('Public baseline requires a uniform bias grid')
    model=Baseline(bias=v)
    ix=np.clip(np.round((g/9.5+4)/.05).astype(int),0,len(model.nu_fine)-1)
    Q=np.array([model.cand[r['name']][:,ix].ravel() for r in model.index],float)
    Q-=Q.mean(1,keepdims=True)
    return model,Q

def baseline(M,kind,lib):
    v,g=axes(kind)
    model,Q=reference(kind)
    assert [r['name'] for r in model.index]==lib.names
    Y=np.stack([prep(m,v).ravel() for m in M]).astype(float)
    Y-=Y.mean(1,keepdims=True)
    den=np.linalg.norm(Y,axis=1)[:,None]*np.linalg.norm(Q,axis=1)[None,:]
    R=(Y@Q.T)/(den+1.e-12)
    # Check against unmodified official matcher for the first observation of each batch.
    ref=model.scores(M[0],g)
    np.testing.assert_allclose(R[0],[ref[key] for key in lib.names],atol=2.e-6,rtol=0.)
    return -R

def registration(S,T,parent,kind):
    """Align the narrow observed patch to the broad survey with no theory library.

    Grid-search +/- 2 V, +/- 6 percent and +/- 3 meV. Use only a common overlap
    region that stays in bounds for every candidate. Linear interpolation along
    gate. Unit-length affine-detrended spectra retain only the energy shape.
    """
    a,b=axes('wide');v,g=axes(kind)
    select=np.abs(g)<=28
    z=g[select];ij=np.flatnonzero(np.abs(v)<=37)
    v=v[ij]
    Q=poly_basis(v,1)
    V=prep_maps(T[:,ij,:][:,:,select],Q)
    shift=np.arange(-3,3.01,.5)
    origin=v[None,:]-shift[:,None]
    assert origin.min()>=a[0] and origin.max()<=a[-1]
    hi=np.clip(np.searchsorted(a,origin),1,len(a)-1)
    lo=hi-1
    w=(origin-a[lo])/(a[hi]-a[lo])
    maps=np.array([(o,d) for o in np.arange(-2,2.01,.25) for d in np.arange(-.06,.06001,.015)])
    coord=(z[None,:]-maps[:,0:1])/(1+maps[:,1:2])
    assert coord.min()>=b[0] and coord.max()<=b[-1]
    h=np.clip(np.searchsorted(b,coord),1,len(b)-1)
    l=h-1
    u=(coord-b[l])/(b[h]-b[l])
    out=np.empty(len(T));flat=np.empty(len(T))
    cen=np.argmin((maps*maps).sum(1));s0=np.argmin(np.abs(shift))
    for k in range(len(S)):
        rows=np.flatnonzero(parent==k)
        if not len(rows):continue
        X=S[k].astype(float)
        # [shift,gate,bias], projected but not scaled until after interpolation.
        R=((1-w)[:,:,None]*X[lo]+w[:,:,None]*X[hi]).transpose(0,2,1)
        R=R-(R@Q)@Q.T
        n=(R*R).sum(2)
        ab=(R[:,1:]*R[:,:-1]).sum(2)
        denom=np.sqrt(np.maximum(1e-20,(1-u)**2*n[:,l]+(u**2)*n[:,h]+2*u*(1-u)*ab[:,l]))
        # Correlate with every gate column, then gather the two bracketing columns.
        dot=V[rows].reshape(-1,len(v))@R.reshape(-1,len(v)).T
        dot=dot.reshape(len(rows),len(z),len(shift),len(b)).transpose(0,2,1,3)
        idx=np.arange(len(z))[None,:]
        corr=((1-u)*dot[:,:,idx,l]+u*dot[:,:,idx,h])/denom[None,:,:,:]
        loss=1.-(np.maximum(corr,0)**2).mean(-1)
        out[rows]=loss.min((1,2))
        flat[rows]=loss[:,s0,cen]
    return out,flat

def controls(S,T,parent,lib,kind,delta=.02):
    reg,raw=registration(S,T,parent,kind)
    result={'align':reg,'unaligned':raw}
    v,_=axes(kind)
    if np.ptp(np.diff(v))<1.e-10:
        s=baseline(S,'wide',lib)
        t=baseline(T,kind,lib)
        P=lib.labels()
        result.update(official=nominal_pair(s,t,parent,P,delta),
                      official_angle=np.abs(P[s.argmin(1)[parent],0]-P[t.argmin(1),0]))
    return result
