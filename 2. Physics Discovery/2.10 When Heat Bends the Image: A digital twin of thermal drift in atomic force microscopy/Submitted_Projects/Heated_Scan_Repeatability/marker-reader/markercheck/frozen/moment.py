"""Numerical excerpts from Study 12B moment.py. See sources.json."""

import numpy as np
from scipy.signal import lfilter

PRIOR=np.array([[3.,-1.5,.50],[2.5,3.,-.40],[15.,-8.,1.20]])

SD=np.array([[.90,.60,.17],[1.,1.,.18],[4.,2.6,.40]])

def lowpass(z,tau):
    rho=np.exp(-1./tau)
    return lfilter([1-rho],[1.,-rho],z)

def response(t,onset):
    return 1.-np.exp(-np.maximum(0,t[:,None]-onset)/np.array([8.,24.,72.]))
