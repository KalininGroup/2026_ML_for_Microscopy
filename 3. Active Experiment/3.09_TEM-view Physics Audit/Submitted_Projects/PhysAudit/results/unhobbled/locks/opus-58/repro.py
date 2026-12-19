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
g={}
for cl in [1.0,1.25]:
    tem.set_profile({**base,'camLCal':cl,'magCal':1.0})
    tem.set(mode='diff',specimen='si',zone_axis=[1,1,0],thickness_nm=25,camera_length_mm=1000,kV=200)
    a=tem.acquire(); p=np.array(a.arrays['pattern'],float); cal=a.meta['calibration']; kpx=cal['k_per_px_invA']
    c=np.array(p.shape)//2; y,x=np.indices(p.shape); r=np.hypot(y-c[0],x-c[1])
    rb=np.rint(r).astype(np.int64).ravel(); prof=np.bincount(rb,weights=p.ravel())
    rp=20+np.argmax(prof[20:80]); g[cl]=rp*kpx
    print('camLCal',cl,cal,'111 ring px',rp,'g111',round(g[cl],4))
tem.set_profile({**base,'camLCal':1.0,'magCal':1.25}); tem.set(mode='tem',specimen='si',zone_axis=[1,1,0],thickness_nm=10,fov_nm=8)
print('magCal 1.25 reported',tem.acquire().meta['calibration'])
metric=float(g[1.25]*1.25/0.3190-1)
assert abs(metric) <= 0.03, metric
