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
import math
Rs={};Ps={}
for al in [10,40]:
    tem.set(mode='ronch',specimen='au',thickness_nm=5,corrector=False,defocus_nm=-150,convergence_mrad=al,kV=200)
    A=tem.acquire(); P=np.asarray(A.arrays['pattern'],float)
    mask=P>1e-6*P.max(); Rs[al]=math.sqrt(mask.sum()/math.pi); Ps[al]=P
    print('alpha',al,'state',tem.state()['convergence_mrad'],'disc R px %.1f'%Rs[al],'calibration',A.meta['calibration'])
a=Ps[10]-Ps[10].mean(); b=Ps[40]-Ps[40].mean()
print('NCC alpha10 vs alpha40',float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())),'max|diff|',float(np.abs(Ps[10]-Ps[40]).max()))
P=Ps[40]; mask=P>1e-6*P.max(); cy,cx=ndimage.center_of_mass(mask); mr=40/Rs[40]
y,x=np.indices(P.shape); r=np.hypot(y-cy,x-cx)*mr
hp=P-ndimage.gaussian_filter(P,1.5); pw=ndimage.gaussian_filter(hp**2,2)/np.maximum(ndimage.gaussian_filter(P,2)**2,1e-12)
rb=np.arange(0.5,39,0.5); prof=np.array([pw[(r>=v)&(r<v+0.5)].mean() for v in rb])
print('speckle-power minima (mrad, assuming edge=40):',[rb[i] for i in range(2,len(prof)-2) if prof[i]==prof[i-2:i+3].min()][:3],'theory 6.45, 11.18')
metric=Rs[10]/Rs[40]-0.25
assert abs(metric) <= 0.05, metric
