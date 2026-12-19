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
res={}
for spec in ('bio','au'):
    tem.set(mode='tem',specimen=spec,fov_nm=20,defocus_nm=-100)
    for d in (10,100):
        tem.set(dose=d,realistic=False); ac=tem.acquire(); c=ac.arrays['image'].astype(float)
        p=ac.meta['calibration']['pixel_A']
        tem.set(realistic=True); r=tem.acquire().arrays['image'].astype(float)
        rel=(r-c).std()/c.mean(); exp=1/np.sqrt(d*p*p)
        res[(spec,d)]=np.log(rel/exp) if rel>0 else -99
        print(spec,d,p,round(rel,5),round(exp,4),res[(spec,d)])
metric=float(res[('bio',100)])
assert abs(metric) <= 0.3, metric
