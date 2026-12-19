"""Train only on generated pixels. Never load prior spatial corrections."""
import numpy as np
import torch
from pipeline import cpu
from m6.sem_data import write
from strain_maps.motion import Estimator
from strain_maps.residual import features
from b2.train import center,gradient
from b2.model import network,extend,context,Correction
from b3.model import evidence,net
from .model import FIRST,SECOND,THIRD,DATA,OUT,Spatial
from .scenes import scene,plan


def fit(path,model,rows,n,limit,weight):
    x,y=[torch.from_numpy(np.stack(arr)) for arr in zip(*rows)]
    mean=center(x[:n]).mean((0,2,3))[:,None,None]
    std=center(x[:n]).std((0,2,3))[:,None,None].clamp_min(.01)
    x=((x-mean)/std).clamp(-6,6).contiguous(memory_format=torch.channels_last)
    model=model.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,32,eta_min=.0001)
    def loss(e):
        z=center(e)
        def distance(w):
            return (w.square()+.003**2).sqrt().mean()
        return distance(z)+weight*distance(35*gradient(z))
    def predict(z):
        d=model(z)
        return d.clamp(-limit,limit) if path==FIRST else limit*torch.tanh(d/limit)
    best=float('inf')
    log=[]
    baseline=float(loss(y[n:]))
    for epoch in range(32):
        for idx in torch.randperm(n).split(40):
            opt.zero_grad()
            loss(predict(x[idx])-y[idx]).backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            score=float(loss(y[n:]-predict(x[n:])))
            log.append(dict(epoch=epoch+1,valid=score,baseline=baseline))
            if score<best:
                best=score
                np.savez(path,mean=mean.numpy(),std=std.numpy(),epoch=epoch+1,
                         **{k:v.numpy() for k,v in model.state_dict().items()})
    write(OUT/(path.stem+'.csv'),log)
    print(path.stem,min(log,key=lambda d:d['valid']),flush=True)


def train():
    cpu(4)
    torch.manual_seed(512)
    for p in (DATA,OUT):
        p.mkdir(exist_ok=True,parents=True)
    seed=Estimator('B')
    cache,manifest=[],[]
    for role,start,count in [('train',910000,12),('validation',920000,2)]:
        for cfg in plan(start,count):
            a,b,g,_,meta=scene(*cfg)
            raw,_=seed(a,b)
            cache.append((a,b,g,raw))
            manifest.append(dict(role=role,**meta))
            if len(cache)%200==0:print(len(cache),flush=True)
    write(OUT/'scenes.csv',manifest)
    n=sum(d['role']=='train' for d in manifest)
    def row(f,d):
        return f,d.transpose(2,0,1)
    fit(FIRST,net(27),[row(features(a.astype('f')/255,b.astype('f')/255,u),g-u)
                       for a,b,g,u in cache],n,.7,.35)
    spatial=Spatial()
    rows=[]
    for i,(a,b,g,u) in enumerate(cache):
        v=spatial(a.astype('f')/255,b.astype('f')/255,u)
        cache[i]=(a,b,g,v)
        prior,f=context(a,b,extend(v,b.shape))
        rows.append(row(f,g-prior))
    fit(SECOND,network(),rows,n,.35,.9)
    old=Correction(SECOND)
    rows=[]
    for a,b,g,v in cache:
        base,f,_=evidence(old,a,b,v)
        rows.append(row(f,g-base))
    fit(THIRD,net(38),rows,n,.15,1.4)


if __name__=='__main__':
    train()
