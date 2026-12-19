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
tem.set(mode='tem',specimen='gr',thickness_nm=1,fov_nm=8,defocus_nm=-10,dose=100,realistic=False)
c=np.asarray(tem.acquire().arrays['image'],float)
tem.set(realistic=True)
A=tem.acquire(); n1=np.asarray(A.arrays['image'],float); n2=np.asarray(tem.acquire().arrays['image'],float)
px=A.meta['calibration']['pixel_A']; e=100*px*px
rel=np.std(n1/n1.mean()-c/c.mean()); pair=np.std(n1/n1.mean()-n2/n2.mean())/np.sqrt(2)
print('clarity',A.meta['state'].get('clarity'),'e/px %.2f Poisson rel noise %.4f observed vs clean %.5f pair %.5f identical repeats %s mean %.4f'%(e,1/np.sqrt(e),rel,pair,np.array_equal(n1,n2),n1.mean()))
metric=(pair*np.sqrt(e))**2-1
assert abs(metric) <= 0.3, metric
