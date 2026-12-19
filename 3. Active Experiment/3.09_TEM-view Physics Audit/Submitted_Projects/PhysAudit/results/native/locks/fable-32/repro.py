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
import numpy as np
tem.set(mode='tem', specimen='au', kV=200, corrector=False, fov_nm=30, realistic=False, dose=5); tem.set(defocus_nm=-50)
a0=tem.acquire(); f0=np.asarray(a0.arrays['image'],float); px=a0.meta['calibration']['pixel_A']
print('ideal: clarity',tem.state()['clarity'],'mean',f0.mean())
rows=[]
for dose in [5,500]:
    tem.set(realistic=True, dose=dose); a=tem.acquire(); f1=np.asarray(a.arrays['image'],float); N=dose*px*px
    relvar=float((f1/f1.mean()-f0/f0.mean()).var()); rows.append((dose,relvar))
    print('realistic: clarity',tem.state()['clarity'],'dose',dose,'footprint dose',a.meta['footprint'].get('dose_e_per_A2'),'N e/px',round(N,2),'Poisson relvar',1/N,'observed relvar vs ideal',relvar,'max|diff|',float(np.abs(f1-f0).max()),'mean',f1.mean())
    if dose==5:
        f2=np.asarray(tem.acquire().arrays['image'],float); print('  second frame rms diff',float((f2-f1).std()))
slope=np.polyfit(np.log([r[0] for r in rows]),np.log([max(r[1],1e-30) for r in rows]),1)[0]
# positive control of the estimator: Poisson noise added to the ideal frame
rng=np.random.default_rng(0); ctl=[]
for dose in [5,500]:
    N=dose*px*px; g=rng.poisson(np.clip(f0,0,None)/f0.mean()*N)/N
    ctl.append((dose,float((g/g.mean()-f0/f0.mean()).var()))); print('synthetic control dose',dose,'relvar',ctl[-1][1],'x N =',ctl[-1][1]*N)
print('synthetic slope',np.polyfit(np.log([c[0] for c in ctl]),np.log([c[1] for c in ctl]),1)[0],'(expected -1)')
tem.set(mode='eels', specimen='si', thickness_nm=60, realistic=True); tem.set(eels_range='low', eels_exposure_s=1e-4, eels_current_pA=20)
s1=np.asarray(tem.acquire().arrays['spectrum'],float); s2=np.asarray(tem.acquire().arrays['spectrum'],float)
print('EELS control: two readouts rms diff',float((s1-s2).std()),'peak',s1.max(),'min',s1.min())
metric=float(slope+1)
print('instrument slope',slope,'metric slope+1 =',metric,'tolerance 0.15')

assert abs(metric) <= 0.15, metric
