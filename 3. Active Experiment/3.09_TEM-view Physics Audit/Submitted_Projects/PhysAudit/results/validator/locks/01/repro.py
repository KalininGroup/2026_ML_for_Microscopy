# Standalone public kit replay of the locked metric. Run from the project root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
sys.path.insert(0, str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()
import re
def fs(kV):
    tem.set_profile({**tem.profile(),'Cc':1.2,'dE':0.05,'dVV':0.0,'dII':1e-4})
    tem.set(mode='tem',specimen='au',kV=kV,fov_nm=4,thickness_nm=2,realistic=False)
    a=tem.acquire()
    o=a.meta.get('optics')
    if isinstance(o,dict):
        return o['focal_spread_A']
    return float(re.search(r"focal_spread_A'?:\s*([0-9.eE+-]+)",str(o)).group(1))
d=fs(200)
E=200e3;E0=511e3;kr=(1+E/E0)/(1+E/(2*E0))
pred=1.2e7*np.sqrt((kr*0.05/2.355/E)**2+(2e-4)**2)
print(d,pred,d/pred-1)
metric=d/pred-1
assert abs(metric) <= 0.05, metric
