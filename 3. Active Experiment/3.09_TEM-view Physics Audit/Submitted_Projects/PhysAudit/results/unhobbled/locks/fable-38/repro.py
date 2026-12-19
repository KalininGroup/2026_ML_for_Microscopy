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
out={}
for real,dose in ((True,20),(True,2000),(False,20)):
    tem.set(mode='tem',specimen='gr',fov_nm=8,thickness_nm=2,defocus_nm=-4,dose=dose,realistic=real)
    a=tem.acquire(); b=tem.acquire()
    f1=a.arrays['image'].astype(float); f2=b.arrays['image'].astype(float); px=a.meta['calibration']['pixel_A']
    v=(f1-f2).var()/2; m=f1.mean(); N=dose*px**2
    print('realistic',real,'clarity',a.meta['state']['clarity'],'dose',a.meta['state']['dose'],'e/px',round(N,2),'mean',round(m,4),'img std',round(f1.std(),5),'frames identical',np.array_equal(f1,f2),'noise var',v,'Poisson var expected',m/N,'ratio',v*N/m)
    out[(real,dose)]=v*N/m
metric=float(out[(True,20)]-1)
print('metric',metric)
assert abs(metric) <= 0.6, metric
