"""Audit only. Mask trace locations before independently estimating topographic shifts."""
import os
from pathlib import Path
import numpy as np
import cv2
import candidate
import csv

def run():
    data=np.load(Path(os.environ['PRIOR'])/'field.npy',mmap_mode='r')
    pos,m=candidate.predict(data[:,6])
    centers=np.array([np.nanmedian(pos[:,k],axis=0) for k in range(m.shape[1])])
    rows=[]
    for channel,name in [(0,'height'),(2,'deflection'),(4,'zsensor'),(6,'current')]:
        last=None
        for t,frame in enumerate(data[:,channel]):
            x=frame-np.median(frame,axis=0)
            x-=np.median(x,axis=1)[:,None]
            f=candidate._blur(x,1.1)-candidate._blur(x,4)
            bg=np.clip(f/max(candidate._scale(f),1e-15),-3,3)
            for y,h in centers:
                cv2.circle(bg,(int(round(h)),int(round(y))),30,0,-1)
            if t:
                shift,score,prom,votes,ok=candidate._motion(last,bg)
                use=m[t]&m[t-1]
                err=np.linalg.norm(pos[t,use]-pos[t-1,use]-shift,axis=1)
                rows.append(dict(channel=name,scan=t+24,dy=shift[0],dx=shift[1],strength=score,prominence=prom,
                    votes=votes,accepted=int(ok),common=int(use.sum()),median_residual_px=np.median(err) if ok and len(err) else ''))
            last=bg
        good=[r for r in rows if r['channel']==name and r['accepted']]
        err=[r['median_residual_px'] for r in good if r['common']]
        print(name,len(good),'/81',len(err),'with peaks',np.median(err) if err else None)
    with open('auxiliary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':run()
