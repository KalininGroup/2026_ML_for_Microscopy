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
def lattice_px(magCal):
    tem.set_profile({**base,'magCal':magCal}); tem.set(mode='tem',specimen='gr',kV=200,fov_nm=6,defocus_nm=-4,thickness_nm=2)
    a=tem.acquire(); im=a.arrays['image'].astype(float); N=im.shape[0]; w=np.outer(np.hanning(N),np.hanning(N))
    F=np.abs(np.fft.fftshift(np.fft.fft2((im-im.mean())*w))); yy,xx=np.indices(F.shape); r=np.hypot(yy-N//2,xx-N//2)
    Fm=np.where((r>12)&(r<60),F,0); y,x=np.unravel_index(np.argmax(Fm),F.shape)
    sl=F[y-2:y+3,x-2:x+3]; Y,X=np.mgrid[-2:3,-2:3]; yc=y+(sl*Y).sum()/sl.sum(); xc=x+(sl*X).sum()/sl.sum()
    return N/np.hypot(yc-N//2,xc-N//2)
p1=lattice_px(1.0); p2=lattice_px(1.2); p3=lattice_px(0.8)
print('graphene 2.13 Å period: magCal 1.0 → %.3f px ; 1.2 → %.3f px (ratio %.3f, label implies 1.200) ; 0.8 → %.3f px (ratio %.3f, label implies 0.800)'%(p1,p2,p2/p1,p3,p3/p1))
def spot_px(camLCal):
    tem.set_profile({**base,'camLCal':camLCal}); tem.set(mode='diff',specimen='si',kV=200,zone_axis=[0,0,1],thickness_nm=10,fov_nm=8,camera_length_mm=1000)
    a=tem.acquire(); P=a.arrays['pattern'].astype(float); yy,xx=np.indices(P.shape); r=np.hypot(yy-P.shape[0]//2,xx-P.shape[1]//2)
    y0,x0=np.unravel_index(np.argmax(P),P.shape); Q=np.where((r>40)&(r<120),P,0); y,x=np.unravel_index(np.argmax(Q),Q.shape); sl=P[y-3:y+4,x-3:x+4]; Y,X=np.mgrid[-3:4,-3:4]
    return np.hypot(y+(sl*Y).sum()/sl.sum()-y0,x+(sl*X).sum()/sl.sum()-x0)
s1=spot_px(1.0); s2=spot_px(1.3)
print('control camLCal: Si 220 radius %.2f px → %.2f px at camLCal=1.3, ratio %.3f (label implies 1.300: correct sense)'%(s1,s2,s2/s1))
metric=float(p2/p1-1.2); print('metric',metric)
assert abs(metric) <= 0.05, metric
