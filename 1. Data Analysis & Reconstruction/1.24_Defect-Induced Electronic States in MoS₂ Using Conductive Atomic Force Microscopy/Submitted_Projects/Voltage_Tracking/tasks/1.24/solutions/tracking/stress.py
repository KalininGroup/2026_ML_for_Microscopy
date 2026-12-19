import numpy as np
from smoke import validate,generate
from scipy.optimize import linear_sum_assignment
import cv2
import sys
import csv
import smoke
from importlib import import_module

def run(name,seed):
    smoke.candidate=import_module(name)
    for mode,k in [('textured_null',0),('moving',5),('static',2),('shift',3),('blocked',3),('jump4',3),('jump7',3),('texture',4),('close',2),('double',2),('constant',0),('masked',3)]:
        n=24
        a,b=generate(n,k,seed,'texture' if mode in ('texture','textured_null') else 'single')
        rng=np.random.default_rng(seed)
        y,x=np.mgrid[:256,:256]
        if mode=='static':
            bg=cv2.GaussianBlur(rng.normal(size=y.shape),(0,0),3)*3
            a+=bg
        if mode=='constant':
            a[:]=cv2.GaussianBlur(rng.normal(size=y.shape),(0,0),3)
        if mode in ('shift','jump4','jump7'):
            jump={'shift':20,'jump4':4,'jump7':7}[mode]
            a[n//2:]=np.roll(a[n//2:],jump,axis=1)
            b[n//2:,:,0]+=jump
        if mode=='blocked':
            a[6:16]=rng.normal(size=a[6:16].shape)
            b[6:16]=np.nan
        if mode=='masked':
            a[4:21]=rng.normal(size=a[4:21].shape)
            b[4:21]=np.nan
        if mode in ('close','double'):
            for t in range(n):
                if mode=='double' and not 8<=t<14:continue
                h,w=b[t,0]+[8,0]
                a[t]+=(-1 if t>=n//2 else 1)*4*np.exp(-((y-h)**2+(x-w)**2)/24)
        p,m,e=validate(a)
        d=np.linalg.norm(p[:,:,None,:]-b[:,None,:,:],axis=3)
        count=(d<=4).sum(axis=0)
        i,j=linear_sum_assignment(-count)
        good=int(count[i,j].sum())
        spans=int((m[:n//2].any(0)&m[n//2:].any(0)).sum())
        print(name,seed,mode,'K',m.shape[1],'within4',good,'/',np.isfinite(b[:,:,0]).sum(),'extra',int(m.sum()-good),'spans',spans,'drift',sum(a[-1] for a in e['drift']))
if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name,761)
