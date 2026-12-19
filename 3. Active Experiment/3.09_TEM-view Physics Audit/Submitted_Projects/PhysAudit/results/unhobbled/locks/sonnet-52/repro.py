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

tem.set(mode="tem",specimen="bio",dose=1,realistic=True)
tem.fresh_specimen(); A=tem.acquire(); a=np.array(A.arrays['image'],float)
tem.fresh_specimen(); b=np.array(tem.acquire().arrays['image'],float)
px=A.meta['calibration']['pixel_A']
obs=np.std(a-b)/np.sqrt(2)/a.mean()
exp_=1/np.sqrt(1*px**2)
print(obs,exp_)
metric=obs/exp_-1

assert abs(metric) <= 0.3, metric
