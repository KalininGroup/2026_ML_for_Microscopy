"""A continuous counterfactual removes the renderer's nearest-filling signatures.

This is an intentional stress test. Blending across a jump is not an assumption
about microscopic phase coexistence. Use the same public noise and tip operator.
"""
import numpy as np
from cascade_hunters._pseudoexp import TheoryCascade,gate_to_nu

def support(lib):
    common=np.array(sorted(set.intersection(*(set(it['nu']) for it in lib.items))))
    assert len(common)>50 and np.all(np.diff(common)>0)
    return common

def interpolate(item,nu):
    idx=np.searchsorted(item.nu,nu)
    idx=np.clip(idx,1,len(item.nu)-1)
    lo,hi=idx-1,idx
    d=(np.clip(nu,item.nu[0],item.nu[-1])-item.nu[lo])/(item.nu[hi]-item.nu[lo])
    return tuple((1-d[:,None])*A[lo]+d[:,None]*A[hi] for A in [item.Af,item.Ac])

def restrict(item,common):
    ix=np.searchsorted(item.nu,common)
    np.testing.assert_array_equal(item.nu[ix],common)
    return TheoryCascade(item.w,common,item.Af[ix],item.Ac[ix],item.meta)

def render_rows(item,p,gate):
    """Integrate the piecewise-linear filling dependence at the true gate values.

    Return a temporary cascade with exactly one entry per measured gate so that
    make_pseudo applies its ordinary resolution kernels without applying the
    filling broadening a second time. Boundary weights are clipped.
    """
    nu=gate_to_nu(gate,p['V_cnp'],p['dV_per_nu'],p['c_nl'])
    assert np.all(np.diff(nu)>0)
    xs,ws=np.polynomial.hermite_e.hermegauss(7);ws/=ws.sum()
    x=nu[:,None]+xs[None,:]*p['sigma_nu']
    hi=np.clip(np.searchsorted(item.nu,x),1,len(item.nu)-1)
    lo=hi-1
    d=(np.clip(x,item.nu[0],item.nu[-1])-item.nu[lo])/(item.nu[hi]-item.nu[lo])
    W=np.zeros((len(nu),len(item.nu)))
    row=np.arange(len(nu))[:,None]
    np.add.at(W,(row,lo),(1-d)*ws[None,:])
    np.add.at(W,(row,hi),d*ws[None,:])
    assert np.allclose(W.sum(1),1) and W.min()>-1e-10
    q=dict(p,sigma_nu=0.)
    return TheoryCascade(item.w,nu,W@item.Af,W@item.Ac,item.meta),q

def audit_extent(item,p,g):
    v=gate_to_nu(g,p['V_cnp'],p['dV_per_nu'],p['c_nl'])
    gap=np.max(np.abs(v[:,None]-item.nu[None,:]).min(1))
    outside=(v<item.nu[0]-1.e-9)|(v>item.nu[-1]+1.e-9)
    return int(outside.sum()),float(gap)
