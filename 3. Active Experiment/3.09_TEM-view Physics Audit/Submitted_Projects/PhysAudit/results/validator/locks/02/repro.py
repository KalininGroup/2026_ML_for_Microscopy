# Standalone public kit replay of the locked metric. Run from the project root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
sys.path.insert(0, str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()
base=dict(mode='tem',specimen='au',kV=200,fov_nm=8,defocus_nm=-4)
tem.set(**base,realistic=False,dose=25)
C=tem.acquire();c=np.asarray(C.arrays['image'],float);px=float(C.meta['calibration']['pixel_A'])
tem.set(**base,realistic=True,dose=25)
st=tem.state();print('clarity',st.get('clarity'),'dose',st.get('dose'))
r=np.asarray(tem.acquire().arrays['image'],float)
r2=np.asarray(tem.acquire().arrays['image'],float)
d=r-c
sigma=float((d-d.mean()).std()/c.mean())
N=25*px**2
print('N/px %.3f sigma_rel obs %.4g expected %.3f'%(N,sigma,1/np.sqrt(N)))
print('real==clean',np.array_equal(r,c),'repeat identical',np.array_equal(r,r2),'max|d| %.3g'%np.abs(d).max())
metric=float(sigma*np.sqrt(N)-1)
print('metric',metric)
assert abs(metric) <= 0.5, metric
