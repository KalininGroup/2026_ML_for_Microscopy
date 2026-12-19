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
tem.set(mode='tem',specimen='au',fov_nm=20,defocus_nm=-100,corrector=False,kV=200,realistic=True,dose=1e6)
ref=np.array(tem.acquire().arrays['image'],float)
tem.set(dose=10); a=tem.acquire(); i1=np.array(a.arrays['image'],float); px=a.meta['calibration']['pixel_A']
N=10*px**2
Q=((i1/i1.mean()-ref/ref.mean()).var())*N
print('TEM clarity',tem.state()['clarity'],'Q',Q,'max abs diff',np.abs(i1-ref).max())
tem.set(mode='stem',specimen='au',fov_nm=8,dose=1e7,realistic=True); s_ref=np.array(tem.acquire().arrays['image'],float)
tem.set(dose=10); s1=np.array(tem.acquire().arrays['image'],float); s2=np.array(tem.acquire().arrays['image'],float)
print('STEM rel diff var',(s1/s1.mean()-s_ref/s_ref.mean()).var(),'frames identical',np.allclose(s1,s2))
metric=float(Q-1)
assert abs(metric) <= 0.5, metric
