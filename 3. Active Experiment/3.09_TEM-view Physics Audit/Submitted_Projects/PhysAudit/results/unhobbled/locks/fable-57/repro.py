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
def ring_top(P,kpp,r,n=4,tol=0.02,R=5):
    c=P.shape[0]//2; yy,xx=np.indices(P.shape); kr=np.hypot(yy-c,xx-c)*kpp
    Q=np.where(np.abs(kr-r)<tol,P,0).copy(); vals=[]
    for i in range(n):
        y,x=np.unravel_index(np.argmax(Q),Q.shape); d=np.hypot(yy-y,xx-x)
        bg=np.median(P[(d>R+1)&(d<R+4)]); vals.append((P[d<=R]-bg).sum()); Q[d<=2*R]=0
    return np.mean(vals)
res={}
for spec,th,g,nm in (('si',5,np.sqrt(8)/5.431,'Si220'),('si',5,4/5.431,'Si400'),('au',3,2/4.078,'Au200')):
    for T,holder in ((293,'room'),(900,'heat')):
        tem.set(mode='diff',specimen=spec,zone_axis=[0,0,1],thickness_nm=th,fov_nm=8,holder=holder,temperature_K=T)
        a=tem.acquire(); P=a.arrays['pattern'].astype(float); kpp=a.meta['calibration']['k_per_px_invA']
        c=P.shape[0]//2; yy,xx=np.indices(P.shape); d0=np.hypot(yy-c,xx-c)
        res[(nm,T)]=(ring_top(P,kpp,g),P[d0<=5].sum(),a.meta['specimen_temperature_K'])
    print(nm,'T meta %.1f / %.1f K'%(res[(nm,293)][2],res[(nm,900)][2]),'ln[I_g(900)/I_g(293)] = %.4f ; direct beam ln ratio %.5f'%(np.log(res[(nm,900)][0]/res[(nm,293)][0]),np.log(res[(nm,900)][1]/res[(nm,293)][1])))
print('Debye-Waller expectation: Si220 -0.127, Si400 -0.255, Au200 ~ -0.15 (all negative)')
metric=float(np.log(res[('Si220',900)][0]/res[('Si220',293)][0])+0.127); print('metric',metric)
assert abs(metric) <= 0.08, metric
