"""Sensitivity to choice of Au corner, derivative smoothing and upper cutoff."""
import h5py
import numpy as np
from physics import invert

with h5py.File('runs/gate.h5') as h:
    for name in ['Co','L0','L1','L2','L3']:
        cases = []
        for i in range(4):
            d = h['df_'+name][:]-h['df_corner'+str(i)][:]
            for window in (5,11,21):
                for n in (2001,2501,3001):
                    f,u = invert(d[:n],.01,.4,2080,28520,window)
                    cases.append([f[0],u.min()*1000,h['z_A'][u.argmin()]])
        print(name,'F0 pN, Umin meV, zmin A',np.round(np.min(cases,0),3),np.round(np.max(cases,0),3))
