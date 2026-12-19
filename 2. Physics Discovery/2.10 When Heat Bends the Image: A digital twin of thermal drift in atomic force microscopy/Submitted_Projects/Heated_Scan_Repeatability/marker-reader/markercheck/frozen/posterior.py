"""Numerical excerpts from Study 12B posterior.py. See sources.json."""

import numpy as np
from functools import lru_cache
from .process import low_rank,H
from . import mixture

WIDE_CREEP=np.array([-.37,-.145,0.,.145,.37])

MASS=np.array([.145,.18,.35,.18,.145])

@lru_cache(None)
def widened(event):
    onset=event+np.array([-21.,-10.5,0.,10.5,21.])[:,None,None,None]
    poles=np.array([8.5,14.,23.,38.,62.])[None,:,None,None]
    mag=np.array([-3.36,-2.60,2.60,3.36])[None,None,:,None]
    curves=(mag*(1.-np.exp(-np.maximum(0.,H-onset)/poles))).reshape(100,len(H))
    # Prior over switch times, magnitude/sign and readout creep. Creep is independent.
    return curves,np.log(np.repeat(MASS/20.,20)[:,None]*MASS[None,:])

def state(m,event,rule,cal):
    base,f=low_rank(m,event,0.)
    if rule not in ('wide','hard500'):
        key='small' if rule=='small' else 'free' if rule=='no_sensor' else 'full'
        base=cal[key+'_mu']+(base if key!='free' else 0.)
        # Gentle covariance inflation + learned population uncertainty.
        f=np.concatenate([cal[key+'_F'],.12*f],axis=2)
    old=rule in ('trained500','hard500')
    return base,f,(mixture.hypotheses(event) if old else widened(event)),old
