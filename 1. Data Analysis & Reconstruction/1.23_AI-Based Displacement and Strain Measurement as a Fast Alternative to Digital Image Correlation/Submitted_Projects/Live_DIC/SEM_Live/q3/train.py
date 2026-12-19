"""Extend Q2 training with mixed images. Keep all test pairs separate."""
import cv2 as cv
import numpy as np
from b3.train_confidence import fit,targets
from strain_maps.fields import calculate,support
from q2.model import DATA as BASE,extract,signature
from q2.scenes import plan,scene,GRID
from m6.sem_data import sha,write
from pipeline import cpu
from s1.model import S1
from .model import DATA,OUT,LOCK,HEAD


def mixed(cfg):
    a,b,g,masks,d=scene(*cfg)
    r=np.random.default_rng(cfg[0]+3000000)
    center=r.uniform(74,166,2)
    radius=r.uniform(38,102,2)
    def region(p):
        return (((p-center)/radius)**2).sum(-1)<1
    alpha=cv.GaussianBlur(region(GRID).astype('f'),(0,0),r.uniform(1,4))
    sigma=r.uniform(1,4.6)
    alt=cv.GaussianBlur(b.astype('f'),(0,0),sigma)
    alt+=r.normal(0,r.uniform(.5,11),b.shape)
    b=np.rint(alpha*alt+(1-alpha)*b).clip(0,255).astype('u1')
    masks[2]=region(GRID[::10,::10]+g)
    return a,b,g,masks,dict(d,sigma=sigma)


def train():
    cpu(4)
    for p in (DATA,OUT):
        p.mkdir(exist_ok=True,parents=True)
    LOCK.write_text(signature())
    tracker=S1()
    rows=[]
    for role,start,count in [('train',2100000,10),('cal',2200000,3),('check',2300000,5)]:
        group=[]
        for cfg in plan(start,count):
            if cfg[2] in ('motion','defocus'):
                continue
            a,b,g,masks,d=mixed(cfg)
            q=tracker(a,b)
            y,v=targets(q,calculate(g,support(a.shape)),*masks)
            group.append((extract(a,b,q,(0,0)),y,v))
            rows.append(dict(role=role,**d))
        extra={k:np.stack(a) for k,a in zip(['x','y','ok'],zip(*group))}
        if role!='check':
            with np.load(BASE/f'quality_{role}.npz') as prev:
                assert prev['model'].item()==sha(LOCK)
                extra={k:np.concatenate([prev[k],a]) for k,a in extra.items()}
        np.savez(DATA/f'quality_{role}.npz',**extra,model=sha(LOCK))
        print(role,len(extra['x']),flush=True)
    write(OUT/'added.csv',rows)
    fit(DATA,OUT,LOCK,HEAD)


if __name__=='__main__':
    train()
