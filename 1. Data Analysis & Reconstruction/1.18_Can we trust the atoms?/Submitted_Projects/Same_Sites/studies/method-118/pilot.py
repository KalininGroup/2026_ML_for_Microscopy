"""Fix the tuned cutoff on the 1,152 development images (used throughout the earlier studies) and test the code.
Usage: python -E -B pilot.py"""
import json
import numpy as np
import common as C
import matching
inp=C.root/'identity'/'inputs'/'dev';im=C.rd(inp/'images.npz');ref=C.rd(inp/'reference.npz');n=len(im['shape'])
tot={t:np.zeros(3) for t in C.GRID};teq=[]
for i in range(n):
    x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float);xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);teq.append(C.t_eq(x))
    for t in C.GRID:
        p=C.find(x,1.,t)[0][:,:2];k=len(matching.match(p,xy,2.)[0]);tot[t]+=(k,len(p)-k,len(xy)-k)
f1={('%.2f'%t):float(2*v[0]/(2*v[0]+v[1]+v[2])) for t,v in tot.items()};best=max(C.GRID,key=lambda t:(f1['%.2f'%t],-abs(t-.25)))
(C.here/'pilot.json').write_text(json.dumps(dict(images=n,pooled_f1_by_cutoff=f1,tuned_cutoff=best,t_eq_median=float(np.median(teq)),t_eq_below_025=int(np.sum(np.array(teq)<.25))),indent=1));print(f1,best)
