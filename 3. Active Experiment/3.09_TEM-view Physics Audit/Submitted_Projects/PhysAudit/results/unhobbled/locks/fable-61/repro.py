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
def Tchrom(k,Delta,alpha=0.022,lam=0.025079,n=801):
    qa=alpha/lam; q=np.linspace(-qa,qa,n); QX,QY=np.meshgrid(q,q); A1=(QX**2+QY**2<=qa**2); A2=((QX+k)**2+QY**2<=qa**2)
    ph=((QX+k)**2+QY**2)-(QX**2+QY**2)
    return (A1*A2*np.exp(-0.5*(np.pi*lam*Delta)**2*ph**2)).sum()/(A1.sum())
def acq(dE,Cc):
    tem.set_profile({**base,'sourceSize':0.05,'dE':dE,'Cc':Cc})
    tem.set(mode='stem',specimen='gr',kV=200,convergence_mrad=22,defocus_nm=0,fov_nm=4,detector='haadf',thickness_nm=2)
    a=tem.acquire(); im=a.arrays['image'].astype(float); px=a.meta['calibration']['pixel_A']
    N=im.shape[0]; w=np.outer(np.hanning(N),np.hanning(N)); F=np.abs(np.fft.fftshift(np.fft.fft2((im-im.mean())*w)))/(im.mean()*w.sum())
    f=np.fft.fftshift(np.fft.fftfreq(N,px)); kx,ky=np.meshgrid(f,f); k=np.hypot(kx,ky)
    p=a.arrays['probe'].astype(float)
    return F[(k>0.44)&(k<0.50)].max(),F[(k>0.78)&(k<0.85)].max(),a.meta['optics']['focal_spread_A'],p.max()/p.sum()
r={}
for key,(dE,Cc) in (('lo',(0.05,0.1)),('default',(0.7,1.2)),('hi',(3.0,10.0))):
    r[key]=acq(dE,Cc); D=r[key][2]
    print(key,'dE',dE,'Cc',Cc,'meta focal spread %.1f Å | A(2.13Å)=%.5f A(1.23Å)=%.5f probe peak/sum %.5f | theory T(0.469)=%.4f T(0.813)=%.4f'%(D,r[key][0],r[key][1],r[key][3],Tchrom(0.469,D),Tchrom(0.813,D)))
pred=Tchrom(0.469,r['hi'][2])/Tchrom(0.469,r['lo'][2]); obs=r['hi'][0]/r['lo'][0]
print('2.13 Å: observed hi/lo %.4f predicted %.4f ; default/lo observed %.4f predicted %.4f'%(obs,pred,r['default'][0]/r['lo'][0],Tchrom(0.469,r['default'][2])/Tchrom(0.469,r['lo'][2])))
metric=float(obs-pred); print('metric',metric)
assert abs(metric) <= 0.15, metric
