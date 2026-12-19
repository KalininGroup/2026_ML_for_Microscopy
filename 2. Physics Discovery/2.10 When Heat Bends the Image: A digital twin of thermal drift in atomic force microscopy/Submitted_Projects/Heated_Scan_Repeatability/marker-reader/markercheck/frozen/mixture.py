"""Numerical excerpts from Study 12B mixture.py. See sources.json."""

import numpy as np
from functools import lru_cache
from .process import H

SHIFTS=(-18.,-9.,0.,9.,18.)

CLOCK_MASS=(.07,.18,.50,.18,.07)

POLES=(9.,15.,25.,41.,66.)

MAGNITUDES=(2.25,3.50)    # nm

CREEP=(-.31,-.12,0.,.12,.31)

CREEP_MASS=(.07,.18,.50,.18,.07)

@lru_cache(maxsize=16)
def hypotheses(event):
    # W[j,t] is a possible vertical bend. D[k] is readout drift per visit.
    shifts=np.array(SHIFTS)[:,None,None,None]
    poles=np.array(POLES)[None,:,None,None]
    amp=np.array([-MAGNITUDES[1],-MAGNITUDES[0],*MAGNITUDES])[None,None,:,None]
    curves=amp*(1.-np.exp(-np.maximum(0.,H-event-shifts)/poles))
    curves=curves.reshape(-1,len(H))
    mass=np.repeat(np.asarray(CLOCK_MASS)/20.,20)
    assert np.isclose(mass.sum(),1.) and np.max(abs(mass@curves))<1.e-12
    curves.setflags(write=False)
    prior=np.log(mass[:,None])+np.log(CREEP_MASS)
    prior.setflags(write=False)
    return curves,prior
