"""Simulation-only closed-loop calibration of a separate diagnostic exposure.
The estimator receives only measured exposure, the known coupon and a nominal prior.
No true process parameters or evaluation masks are passed into calibration.
"""
import numpy as np
from dataclasses import replace
from scipy.optimize import minimize_scalar
from twinlitho import TwinLitho, shift

def coupon(size=80):
    y,x=np.indices((size,size))
    # Four asymmetric fiducials at different doses break translation symmetry.
    d=np.zeros((size,size))
    d[(x>=10)&(x<17)&(y>=12)&(y<57)]=2.7
    d[(x>=20)&(x<57)&(y>=15)&(y<22)]=1.8
    d[((x-56)**2+(y-51)**2)<8**2]=3.5
    d[(x>=40)&(x<44)&(y>=36)&(y<62)]=3.0
    return d

def calibrate(dose, observed, prior, radius=4):
    """Fit integer drift, beam gain and core scattering width.
    First coarse grid registration at nominal width, then bounded scalar refinement.
    Assumes exposure (not developed binary mask) is available from a calibrated proxy.
    """
    def fit(blur,dx,dy):
        pred=shift(blur,dx,dy)
        g=np.clip(np.sum(pred*observed)/max(np.sum(pred*pred),1e-12),.6,1.4)
        return np.mean((g*pred-observed)**2),float(g)
    nominal=TwinLitho(replace(prior,gain=1,dx=0,dy=0)).blur(dose)
    ranks=sorted((fit(nominal,dx,dy)[0],dx,dy) for dx in range(prior.dx-radius,prior.dx+radius+1) for dy in range(prior.dy-radius,prior.dy+radius+1))
    best=None
    for _,dx,dy in ranks[:3]:
        def at(core):
            b=TwinLitho(replace(prior,core=core,gain=1,dx=0,dy=0)).blur(dose)
            return fit(b,dx,dy)
        result=minimize_scalar(lambda c:at(c)[0],bounds=(.6,1.8),method='bounded',options={'xatol':.002})
        err,g=at(result.x)
        candidate=(err,dx,dy,g,float(result.x))
        if best is None or candidate<best:best=candidate
    err,dx,dy,g,core=best
    return replace(prior,dx=dx,dy=dy,gain=g,core=core),float(np.sqrt(err))

def uncertainty_map(dose, estimated):
    """Scenario disagreement: fraction of five plausible perturbations predicting exposure.
    Not a calibrated statistical probability."""
    p=estimated
    models=[p]+[replace(p,dx=p.dx+dx,dy=p.dy+dy,gain=p.gain*g,core=p.core*c) for dx,dy,g,c in [(1,0,.97,1.06),(-1,0,1.03,.94),(0,1,.97,1.06),(0,-1,1.03,.94)]]
    return np.mean([TwinLitho(q).forward(dose)>=1 for q in models],axis=0)
