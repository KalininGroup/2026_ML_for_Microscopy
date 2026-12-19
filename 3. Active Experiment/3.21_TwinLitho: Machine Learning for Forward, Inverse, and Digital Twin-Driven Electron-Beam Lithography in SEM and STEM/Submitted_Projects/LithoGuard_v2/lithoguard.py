"""LithoGuard: threshold-aware robust inverse lithography, simulation only."""
import numpy as np
from scipy.optimize import minimize
from dataclasses import replace
from twinlitho import TwinLitho, shift

def scenarios(nominal, robust=True):
    p=nominal.process
    if not robust: return [(nominal,1.)]
    # Predeclared symmetric perturbations; no access to actual held-out evaluator.
    # Nominal is weighted to preserve pattern fidelity. Drift radius one pixel.
    return [(nominal,.50)]+[(TwinLitho(replace(p,dx=p.dx+dx,dy=p.dy+dy,
                                                  gain=p.gain*.94,core=p.core*1.10)),.125)
                               for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]]
def objective(target,models,margin=.10,penalty=.0015):
    """Threshold-margin loss and its exact gradient (flat dose -> (loss, grad))."""
    target=np.asarray(target,float)
    y=2*target-1
    # Normalize classes by foreground fraction; background still penalized.
    fg=max(target.mean(),.03)
    w=np.where(target>0,1/(2*fg),1/(2*max(1-fg,.03)))
    # Squared margin violations penalize threshold mistakes directly.
    def obj(flat):
        d=flat.reshape(target.shape); loss=penalty*d.mean(); grad=np.full(d.shape,penalty)
        for model,weight in models:
            violation=np.maximum(0.,margin-y*(model.forward(d)-1))
            loss+=weight*.5*np.mean(w*violation**2)
            grad+=weight*model.adjoint(-w*y*violation)
        return loss,grad.ravel()/d.size
    return obj

def optimize(target,nominal,robust=True,steps=70,margin=.10,penalty=.0015,models=None):
    """models: optional explicit list of (TwinLitho, weight) scenarios (v2 posterior
    ensemble). When None, the original v1 scenario set is used unchanged."""
    target=np.asarray(target,float)
    if target.ndim!=2 or not np.isin(target,[0,1]).all(): raise ValueError('binary target needed')
    if models is None: models=scenarios(nominal,robust)
    elif not models or any(wt<0 for _,wt in models): raise ValueError('models must be non-empty with non-negative weights')
    obj=objective(target,models,margin,penalty)
    initial=np.clip(shift(2.4*target,-nominal.process.dx,-nominal.process.dy),0,nominal.process.cap)
    result=minimize(obj,initial.ravel(),jac=True,method='L-BFGS-B',
                    bounds=[(0.,nominal.process.cap)]*target.size,
                    options=dict(maxiter=steps,ftol=1e-10,gtol=1e-8,maxcor=8))
    return np.clip(result.x.reshape(target.shape),0,nominal.process.cap)
