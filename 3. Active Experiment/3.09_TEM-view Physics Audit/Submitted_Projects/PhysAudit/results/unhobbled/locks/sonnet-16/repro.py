# Inspect before running. Requires the public kit. Run from repository root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
from scipy import fft, ndimage, optimize, signal, special, stats
sys.path.insert(0,str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()

def g(kV):
    return (1+kV/511.0)/(1+kV/1022.0)
tem.set(mode="tem",realistic=False,kV=200)
tem.set_profile({**tem.profile(),'dE':0.05,'dVV':0,'dII':1e-5,'Cc':1.2})
o=tem.acquire().meta['optics']
pred=1.2e7*np.sqrt((g(200)*0.05/2.355/2e5)**2+(2e-5)**2)
metric=o['focal_spread_A']/pred-1
print(o['focal_spread_A'],pred,metric)

assert abs(metric) <= 0.05, metric
