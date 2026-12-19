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
P0=dict(tem.profile())
def theory(kV,Cc,dE,dVV,dII):
    E=kV*1e3; m0=511e3; f=(1+E/m0)/(1+E/(2*m0)); sE=dE/2.355
    return Cc*1e7*np.sqrt((f*sE/E)**2+(f*dVV)**2+(2*dII)**2)
tem.set_profile({**P0,'dII':1e-5}); tem.set(mode='tem',specimen='gr',kV=200)
o=tem.acquire().meta['optics']
th=theory(200,1.2,0.7,1e-6,1e-5)
metric=float((o['focal_spread_A']-th)/th); print(o['focal_spread_A'],th,metric)
tem.set_profile({**P0,'dII':0.0})
o2=tem.acquire().meta['optics']; th2=theory(200,1.2,0.7,1e-6,0)
print('control dII=0',o2['focal_spread_A'],th2,o2['focal_spread_A']/th2)
assert abs(metric) <= 0.1, metric
