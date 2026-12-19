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
def F(D,holder):
    tem.set(mode='tem',specimen='apo',fov_nm=20,defocus_nm=-1000,corrector=False,kV=200,holder=holder,thickness_nm=0.5,dose=D)
    tem.fresh_specimen()
    a=tem.acquire(); im=np.array(a.arrays['image'],float); px=a.meta['calibration']['pixel_A']
    N=im.shape[0]; im=im-im.mean(); h=np.hanning(N); w=h[:,None]*h[None,:]
    return np.fft.fftshift(np.fft.fft2(im*w)),px,N
F1,px,N=F(1,'ln2'); F30,_,_=F(30,'ln2')
y,x=np.indices(F1.shape); k=np.hypot(y-N//2,x-N//2)/(N*px)
Ne=lambda k: 0.8*(0.245*k**-1.665+2.81)
r={}
for kk in [0.05,0.1,0.25,0.4]:
    m=np.abs(k-kk)<0.03; P1=(np.abs(F1[m])**2).sum()
    r[kk]=np.real((F1[m]*np.conj(F30[m])).sum())/P1
    print('ln2 k',kk,'r30',round(r[kk],3),'G&G',round(np.exp(-29/(2*Ne(kk))),3))
metric=float((np.log(r[0.25])-np.log(r[0.1]))-(-29/(2*Ne(0.25))+29/(2*Ne(0.1))))
assert abs(metric) <= 0.7, metric
