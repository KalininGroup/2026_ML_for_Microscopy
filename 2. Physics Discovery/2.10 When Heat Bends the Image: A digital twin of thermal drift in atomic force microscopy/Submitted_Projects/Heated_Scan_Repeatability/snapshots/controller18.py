"""Causal release times for a pre-verified fixed sensor topology and calibration box only.

All curves have one output per supplied whole-second prefix. The public inputs stop at
the completed heater programme and observed thermometer history. No evaluation truth
is accepted. See noise18.md for commissioning requirements.
"""
from dataclasses import dataclass
import numpy as np
import lag18,kernel18,guard16,rescan15 as a

@dataclass
class Setup:
    model:dict
    prior:object
    lag:object
    forward:object

def prepare(m):
    return Setup(m,guard16.prepare(m),lag18.prepare(m),kernel18.prepare(m))

def bounds(S,p,y,b,e):
    """Return nm bounds and a sticky conflict marker. e is in kelvins AFTER cold subtraction."""
    p,y,b=map(lambda x:np.asarray(x,dtype=float),(p,y,b))
    if y.ndim!=2 or y.shape[1]!=4 or not 1<=len(y)<=1801 or b.shape!=(4,) or not np.isfinite(b).all():
        raise ValueError('Check 1 Hz SW SE NW NE temperatures and their cold baseline')
    if not np.isfinite(e) or e<0.:raise ValueError('Need a nonnegative simultaneous error bound')
    m=S.model;L=len(y)
    T=y-b
    clean=np.isfinite(T).all(1)&(T>=-e-1.e-10).all(1)
    rise=np.where(clean[:,None],T,0.)
    command=a.command(dict(m,env=m['env'][:L]),p)
    carry=S.prior.carry[:L]
    probe=np.min((rise+e)*m['box'],axis=1)
    four=carry*np.minimum.accumulate(probe/carry)
    hf=np.minimum(command,four)
    prior=guard16.predict(S.prior,p,y,b,error_K=e,details=True)
    observed=np.minimum(hf,prior['guard'])
    fwd=kernel18.predict(S.forward,p,y,b,error_K=e,details=True)
    lag=lag18.predict(S.lag,p,y,b,error_K=e,details=True)
    # Reject contradictory prefixes instead of selecting a different explanation.
    bad=np.maximum.accumulate((~clean)|prior['conflict']|fwd['conflict']|lag['conflict'])
    simple=np.minimum.reduce([observed,fwd['screened'],fwd['command']])
    full=np.minimum(simple,lag['guard'])
    output=dict(four=four,HF=hf,observer16=observed,command18=fwd['command'],
              screen18=fwd['screened'],union_control=simple,shared_lag=lag['guard'],combined=full)
    for k in output:
        output[k]=np.where(bad,np.inf,output[k])
    return output,bad
