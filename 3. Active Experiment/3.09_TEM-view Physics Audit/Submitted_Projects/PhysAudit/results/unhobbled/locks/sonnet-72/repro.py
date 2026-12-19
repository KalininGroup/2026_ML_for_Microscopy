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

tem.set(mode="eels",specimen="si",realistic=False,eels_range="low",eels_dispersion=0.25,thickness_nm=50,kV=200,eels_beta_mrad=100,eels_detector="direct",eels_current_pA=1)
a=tem.acquire();S=np.array(a.arrays['spectrum'],float);c=a.meta['calibration']
E=c['energy_start_eV']+np.arange(len(S))*c['energy_eV_per_channel']
zl=S[(E>-4)&(E<3.5)].sum(); tot=S[E>-4].sum()
tl=np.log(tot/zl)
metric=c['t_over_lambda']/tl-1
print(tl,c['t_over_lambda'],metric,c['collection_semi_angle_mrad'])

assert abs(metric) <= 0.2, metric
