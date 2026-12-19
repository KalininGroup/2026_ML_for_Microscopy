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
def bf(al):
    tem.set(mode='4d',specimen='au',convergence_mrad=al,kV=200)
    a=tem.acquire(); d=np.array(a.arrays['datacube'],float).mean(axis=(0,1)); cal=a.meta['calibration']
    cy,cx=ndimage.center_of_mass(d); y,x=np.indices(d.shape); r=np.hypot(y-cy,x-cx); rb=np.rint(r*2).astype(np.int64)
    prof=np.bincount(rb.ravel(),d.ravel())/np.maximum(np.bincount(rb.ravel()),1)
    ok=np.bincount(rb.ravel())>0; rr=(np.arange(len(prof))/2)[ok]; pf=prof[ok]
    rad=rr[np.argmax(pf<0.5*pf[:3].mean())]*cal['detector_mrad_per_px']
    ms=str(a.meta['state']); j=ms.find('alpha4d')
    return tem.state()['convergence_mrad'],rad,ms[j:j+14]
s8,m8,h=bf(8)
print('set 8: state',s8,'hidden',h,'measured BF semi-angle',round(m8,2))
metric=float(s8-m8)
assert abs(metric) <= 1.0, metric
