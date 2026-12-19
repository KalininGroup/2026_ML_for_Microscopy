"""Learn confidence from separate defect-rich scenes with known displacement."""
import numpy as np
from m6.sem_data import write,sha
from b3.train_confidence import fit,targets
from strain_maps.fields import calculate,support
from pipeline import cpu
from s1.model import S1
from .model import DATA,OUT,LOCK,HEAD,extract,signature
from .scenes import scene,plan


def train():
    cpu(4)
    for p in (DATA,OUT):
        p.mkdir(exist_ok=True,parents=True)
    LOCK.write_text(signature())
    tracker=S1()
    rows=[]
    for role,start,count in [('train',1100000,24),('cal',1200000,6),('check',1300000,6)]:
        group=[]
        for cfg in plan(start,count):
            a,b,g,masks,d=scene(*cfg)
            q=tracker(a,b)
            y,v=targets(q,calculate(g,support(a.shape)),*masks)
            group.append((extract(a,b,q,(0,0)),y,v))
            rows.append(dict(role=role,**d))
            if len(group)%240==0:print(role,len(group),flush=True)
        np.savez(DATA/f'quality_{role}.npz',**{k:np.stack(a) for k,a in zip(['x','y','ok'],zip(*group))},
                 model=sha(LOCK))
    write(OUT/'scenes.csv',rows)
    fit(DATA,OUT,LOCK,HEAD)


if __name__=='__main__':
    train()
