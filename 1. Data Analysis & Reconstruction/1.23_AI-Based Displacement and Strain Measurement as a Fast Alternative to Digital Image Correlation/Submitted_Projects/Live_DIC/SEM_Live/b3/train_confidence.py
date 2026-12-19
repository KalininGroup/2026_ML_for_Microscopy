"""Synthetic error labels and independent reason labels for the frozen B3 estimator."""
import numpy as np
import cv2 as cv
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve,average_precision_score
from pipeline import cpu
from m6.sem_data import write,sha
from strain_maps.fields import calculate,support

from .model import OUT,DATA,FILE,net,B3
from .confidence import features,HEAD,NAMES,VECTOR,STRAIN


def corrupt(b,gt,seed):
    rng=np.random.default_rng(seed+30000)
    y,x=np.indices(b.shape,dtype='f')
    zero=np.zeros(gt.shape[:2],bool)
    jump,loss,blur=[zero.copy() for _ in range(3)]
    k=(seed%100)%5
    angle=rng.uniform(-np.pi,np.pi)
    nx,ny=np.cos(angle),np.sin(angle)
    cx,cy=rng.uniform(80,160,2)
    if k==1:
        # Split the target across an oblique line and move both faces apart.
        dist=(x-cx)*nx+(y-cy)*ny
        half=rng.uniform(.65,3.)
        gap=abs(dist)<half
        sign=np.sign(dist)
        b=cv.remap(b,(x-sign*half*nx).astype('f'),(y-sign*half*ny).astype('f'),
                   cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
        b[gap]=rng.integers(0,55)
        z=dist[::10,::10]+gt[...,0]*nx+gt[...,1]*ny
        jump=abs(z)<=16
        gt=gt+np.sign(z)[...,None]*np.float32([half*nx,half*ny])
    if k in (2,3):
        radius=rng.uniform(34,75)
        mask=(x-cx)**2+(y-cy)**2<radius**2
        points=(x[::10,::10]+gt[...,0]-cx)**2+(y[::10,::10]+gt[...,1]-cy)**2<radius**2
        if k==2:
            loss=points
            alt=rng.normal(rng.uniform(50,210),rng.uniform(1,20),b.shape) if seed%2 else np.roll(b,63,axis=0)
        else:
            blur=points
            alt=cv.GaussianBlur(b,(0,0),rng.uniform(2,5)).astype('f')+rng.normal(0,rng.uniform(0,4),b.shape)
        alpha=cv.GaussianBlur(mask.astype('f'),(0,0),2)
        b=((1-alpha)*b+alpha*alt).clip(0,255).astype('u1')
    return b,gt,jump,loss,blur


def targets(q,truth,jump,loss,blur):
    vector=np.linalg.norm(q['uv']-truth['uv'],axis=2)<=VECTOR
    strain=np.max(abs(q['strain']-truth['strain']),axis=2)<=STRAIN
    touched=cv.dilate((jump|loss).astype('u1'),np.ones((5,5),'u1')).astype(bool)
    y=np.stack([vector&~loss,strain&~touched,jump,loss,blur]).astype('f')
    valid=np.stack([truth['valid']]*5)
    valid[1]=truth['strain_valid']
    return y,valid



def assess(y,p,t):
    yes=p>=t
    return dict(n=len(y),observed=y.mean(),predicted=p.mean(),brier=np.mean((p-y)**2),
                constant=np.var(y),ap=average_precision_score(y,p),threshold=t,coverage=yes.mean(),
                precision=y[yes].mean() if yes.any() else None,recall=y[yes].sum()/max(y.sum(),1))


def fit(DATA=DATA, OUT=OUT, FILE=FILE, HEAD=HEAD):
    torch.manual_seed(460)
    def pack(k):
        with np.load(DATA/f'quality_{k}.npz') as d:
            assert d['model'].item()==sha(FILE)
            return [torch.from_numpy(d[t]) for t in ['x','y','ok']]
    x,y,v=pack('train')
    xc,yc,vc=pack('cal')
    xt,yt,vt=pack('check')
    z=x[:,:,3:-3,3:-3]
    mean=z.mean((0,2,3))[:,None,None]
    std=z.std((0,2,3))[:,None,None].clamp_min(.01)
    scale=lambda a:((a-mean)/std).clip(-6,6).contiguous(memory_format=torch.channels_last)
    x=scale(x)
    model=net(x.shape[1],5).to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30,eta_min=.0003)
    weights=torch.tensor([1,1,6,6,6])[:,None,None]
    for _ in range(30):
        for i in torch.randperm(len(x)).split(30):
            loss=binary_cross_entropy_with_logits(model(x[i]),y[i],pos_weight=weights,reduction='none')[v[i]].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        raw=model(scale(xc)).numpy()
        test=model(scale(xt)).numpy()
    params=dict(mean=mean.numpy(),std=std.numpy(),model=sha(FILE))
    rows=[]
    thresholds=[]
    for j,k in enumerate(NAMES):
        a,b=raw[:,j][vc[:,j]],yc[:,j][vc[:,j]].numpy()
        iso=IsotonicRegression(out_of_bounds='clip').fit(a,b)
        params['x'+str(j)],params['p'+str(j)]=iso.X_thresholds_,iso.y_thresholds_
        if j>=2:
            pr,rc,ts=precision_recall_curve(b,iso.predict(a))
            t=ts[np.argmax((2*pr*rc/(pr+rc+1e-8))[:-1])]
            thresholds.append(t)
        else:t=.8
        p=iso.predict(test[:,j][vt[:,j]])
        rows.append(dict(output=k,**assess(yt[:,j][vt[:,j]].numpy(),p,t)))
    np.savez(HEAD,**params,thresholds=thresholds,**{k:v.numpy() for k,v in model.state_dict().items()})
    write(OUT/'quality_check.csv',rows)
    print(rows)
