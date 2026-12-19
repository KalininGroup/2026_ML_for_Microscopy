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

yy,xx=np.mgrid[0:256,0:256]
a0=4.078
def I200(T,h,th=2.0):
    tem.set(mode="diff",realistic=False,specimen="au",thickness_nm=th,zone_axis=[0,0,1],holder=h,temperature_K=T,camera_length_mm=1000)
    a=tem.acquire();p=np.array(a.arrays['pattern'],float);kp=a.meta['calibration']['k_per_px_invA']
    cx=127.5+2/(kp*a0)
    return p[np.hypot(xx-cx,yy-127.5)<9].sum()
r=np.log(I200(900,'heat')/I200(10,'lhe'))
print(r)
metric=r+0.18

assert abs(metric) <= 0.1, metric
