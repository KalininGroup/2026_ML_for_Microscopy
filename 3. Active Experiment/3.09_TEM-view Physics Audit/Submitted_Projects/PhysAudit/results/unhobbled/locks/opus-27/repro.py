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
base=tem.profile()
def fs(kV,dE,dVV,dII,Cc=1.2):
    tem.set_profile({**base,'dE':dE,'dVV':dVV,'dII':dII,'Cc':Cc}); tem.set(mode='tem',kV=kV)
    return tem.acquire().meta['optics']['focal_spread_A']
res={}
for kV in [80,200,300]:
    d0=fs(kV,0.05,0,0); dI=fs(kV,0.05,0,1e-5)
    I_only=np.sqrt(dI**2-d0**2)
    res[kV]=I_only/(2*1.2e7*1e-5)-1
    print(kV,'I-term',round(I_only,2),'expected 240.0')
metric=float(res[300])
assert abs(metric) <= 0.03, metric
