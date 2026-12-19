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
rows=[]
for spec,t in [('sto',1),('sto',3),('sto',6),('sto',12),('si',6)]:
    tem.set(mode='stem', specimen=spec, kV=200, corrector=True, detector='haadf', convergence_mrad=22, fov_nm=3, thickness_nm=t, realistic=False, dose=400)
    tem.set(zone_axis=[0,0,1]); tem.set(defocus_nm=0)
    s=tem.structure(); a=tem.acquire(); im=np.asarray(a.arrays['image'],float)
    rows.append((spec,t,im.mean(),im.max(),s.get('atoms_in_view')))
    print(spec,'t_nm',t,'atoms',s.get('atoms_in_view'),'mean',round(im.mean(),5),'max',round(im.max(),5),'min',round(im.min(),5),'units',a.meta['arrays']['image'].get('units'),'calibration keys',list(a.meta['calibration'].keys()))
r=[x for x in rows if x[0]=='sto']
t=np.array([x[1] for x in r],float); m=np.array([x[2] for x in r]); mx=np.array([x[3] for x in r]); n=np.array([x[4] for x in r],float)
slope=np.polyfit(np.log(t),np.log(m),1)[0]; slope_max=np.polyfit(np.log(t),np.log(mx),1)[0]
print('atoms ratio 12nm/1nm',n[-1]/n[0],'mean ratio',m[-1]/m[0],'max ratio',mx[-1]/mx[0])
print('log-log slope of mean vs thickness',slope,'(expected 1); slope of max',slope_max)
sto6=[x for x in rows if x[0]=='sto' and x[1]==6][0]; si6=[x for x in rows if x[0]=='si'][0]
exp_peak=(2.56*38**1.7)/(1.84*14**1.7); exp_mean=(16.8*38**1.7+16.8*22**1.7+50.4*8**1.7)/(49.9*14**1.7)
print('SrTiO3/Si at 6 nm: peak ratio observed',sto6[3]/si6[3],'expected Z^1.7',exp_peak,'| mean ratio observed',sto6[2]/si6[2],'expected',exp_mean)
metric=float(slope-1)
print('metric slope-1 =',metric,'tolerance 0.3')

assert abs(metric) <= 0.3, metric
