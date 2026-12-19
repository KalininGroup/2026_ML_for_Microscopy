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
out={}; pats={}
for al in [4,8]:
    tem.set(mode='cbed',specimen='si',zone_axis=[1,1,0],thickness_nm=50,convergence_mrad=al,camera_length_mm=1000,kV=200)
    a=tem.acquire(); p=np.array(a.arrays['pattern'],float); N=p.shape[0]; pats[al]=p
    y,x=np.indices(p.shape); r=np.hypot(y-N//2,x-N//2); rb=np.rint(r).astype(np.int64)
    prof=np.bincount(rb.ravel(),p.ravel())/np.maximum(np.bincount(rb.ravel()),1)
    i=np.argmax(prof<0.5*prof[:3].mean()); out[al]=i
    print('alpha set',al,'state',tem.state()['convergence_mrad'],'disk half-max radius px',i,'calib',a.meta['calibration'])
print('bit-identical',np.array_equal(pats[4],pats[8]))
metric=float(out[8]/out[4]/2-1)
assert abs(metric) <= 0.1, metric
