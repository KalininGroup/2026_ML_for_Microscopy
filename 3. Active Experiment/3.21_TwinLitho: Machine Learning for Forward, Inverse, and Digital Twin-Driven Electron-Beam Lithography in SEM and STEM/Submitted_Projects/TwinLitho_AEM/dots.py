import twinlitho_workflows as v
import numpy as np,csv,json
from pathlib import Path
out=Path('trade')
s,t,d=v.load_result(out/'SEM_dots.json')
prior=v.shift(t,-s.dx,-s.dy)
results=[];best=-1
from scipy.ndimage import gaussian_filter
for sigma in [0,1,1.5,2,2.5,3]:
 for offset in np.arange(0,3.01,.25):
    a=d+offset*gaussian_filter(prior,sigma)*5
    lo,hi=0,4
    for _ in range(40):
        mid=(lo+hi)/2
        if np.minimum(4,a*mid).sum()>d.sum():hi=mid
        else:lo=mid
    plan=np.minimum(4,a*lo)
    res=v.run('drive',s,target=t,dose=plan)
    r=res['recipe']
    score=res['scores'][1][0]
    results.append([sigma,offset,plan.mean(),res['scores'][1][-1],score,np.max(res['exposure']),r['estimated_us']])
    if score>best and res['scores'][1][-1]<=.456458333334:
        best=score;winner=res;idx=len(results)-1
print(results[idx])
v.save_json(out/'SEM_dots_adjusted.json',winner)
with open(out/'dot_trial.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['sigma','offset','planned','delivered','iou','peak','us']);w.writerows(results)

