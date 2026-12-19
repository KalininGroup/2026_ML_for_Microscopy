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
def anal(al):
    tem.set(mode='ronch',specimen='au',corrector=False,convergence_mrad=al,defocus_nm=-150,kV=200,thickness_nm=15)
    a=tem.acquire(); p=np.array(a.arrays['pattern'],float); N=p.shape[0]
    y,x=np.indices(p.shape); cy,cx=(N-1)/2,(N-1)/2
    r=np.hypot(y-cy,x-cx); rb=np.rint(r).astype(np.int64)
    prof=np.bincount(rb.ravel(),p.ravel())/np.maximum(np.bincount(rb.ravel()),1)
    edge=np.where(prof>0.3*prof[2:20].mean())[0].max()
    gy,gx=np.gradient(ndimage.gaussian_filter(p,0.8))
    ury=(y-cy)/np.maximum(r,1e-6); urx=(x-cx)/np.maximum(r,1e-6)
    Gr=np.bincount(rb.ravel(),((gy*ury+gx*urx)**2).ravel()); Gt=np.bincount(rb.ravel(),((-gy*urx+gx*ury)**2).ravel())
    A=ndimage.gaussian_filter1d(Gr/np.maximum(Gt,1e-12),1.5); feat=3+np.argmax(A[3:edge-3])
    ms=str(a.meta['state']); i=ms.find('ronchAp')
    return p,edge,feat,tem.state()['convergence_mrad'],ms[i:i+14]
p10,e10,f10,s10,r10=anal(10); p40,e40,f40,s40,r40=anal(40)
mpp=11.18/f10
print('state alpha',s10,s40,'hidden',r10,r40,'edge px',e10,e40,'feature px',f10,f40,'implied mrad/px',round(mpp,3),'edge mrad',round(e10*mpp,1),'bit-identical',np.array_equal(p10,p40))
metric=float(np.log(e40/e10)+np.log(f10/f40)-np.log(4))
assert abs(metric) <= 0.2, metric
