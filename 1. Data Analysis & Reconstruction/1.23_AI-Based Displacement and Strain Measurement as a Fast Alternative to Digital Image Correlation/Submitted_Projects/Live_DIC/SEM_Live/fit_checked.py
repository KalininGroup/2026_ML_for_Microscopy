"""Synthetic-only calibration, held-out tests and independent seed ranges."""
from pathlib import Path
import numpy as np
from pipeline import cpu
from semlive.analysis import Monitor
from semlive.recheck import solve
from m6.dataset import write
dst=Path('review/recheck')
dst.mkdir(exist_ok=True,parents=True)
cpu(4)
from s1.scenes import scene,TEXTURES
from semlive.calibration import MODEL,evidence,allowed
from strain_maps.fields import calculate,support
from semlive.analysis import Uncertain
import torch
from torch import nn
import cv2 as cv

def generate():
    data=[]
    for j in range(44):
        for t in TEXTURES:
            for k in ('rigid','uniform','slip','grains','neck_bend','inclusion','opening'):
                seed=7610000+j*100+TEXTURES.index(t)*10+('rigid','uniform','slip','grains','neck_bend','inclusion','opening').index(k)
                a,b,u,jump,_=scene(seed,t,k)
                sigma=[0,.6,1.2,2.7][j%4]
                if sigma:b=cv.GaussianBlur(b,(0,0),sigma)
                m=Monitor(a,scan='flag')
                try:info,f,cur=m.analyze(b,str(seed))
                except Uncertain:continue
                solve(a,cur,f,m.window,calibrate=False)
                truth=calculate(u,support(a.shape))
                error=np.max(abs(f['strain']-truth['strain']),axis=-1)
                ok=(error<=.001)&(cv.dilate(jump.astype('u1'),np.ones((5,5),'u1'))==0)
                data.append((evidence(f),ok,allowed(f),f['reliable'],np.isfinite(error),j,seed))
        print(j,len(data),flush=True)
    np.savez(dst/'calibration_data.npz',**dict(zip(['x','ok','allowed','base','valid','block','seed'],map(np.stack,zip(*data)))))

def train():
    torch.manual_seed(46)
    with np.load(dst/'calibration_data.npz') as d:
        x=d['x'];y=d['ok'];j=d['block'];valid=d['valid'];good=d['allowed'];base=d['base']
    fit=(j<22)[:,None,None]&valid
    mu=x[fit].mean(0);sd=x[fit].std(0).clip(.01)
    inputs=torch.tensor((x-mu)/sd)
    labels=torch.tensor(y.astype('f'))
    net=nn.Sequential(nn.Linear(x.shape[-1],20),nn.ReLU(),nn.Linear(20,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.006)
    a=inputs[fit];b=labels[fit]
    for _ in range(18):
        for idx in torch.randperm(len(a)).split(1024):
            loss=nn.functional.binary_cross_entropy_with_logits(net(a[idx])[:,0],b[idx])
            opt.zero_grad();loss.backward();opt.step()
    z=net(inputs).detach().numpy()[...,0]
    cal=((j>=22)&(j<28))[:,None,None]&valid&good
    bins=np.array_split(np.argsort(z[cal]),20)
    axis=[z[cal][k].mean() for k in bins]
    rate=np.maximum.accumulate([y[cal][k].mean() for k in bins])
    np.savez(MODEL,mean=mu,std=sd,w=net[0].weight.detach().numpy().T,b=net[0].bias.detach().numpy(),v=net[2].weight.detach().numpy().T,c=net[2].bias.detach().numpy(),axis=axis,rate=rate)
    predicted=np.interp(z,axis,rate)
    results=[]
    for i in range(4):
        test=((j>=36)&(j%4==i))[:,None,None]&valid
        for method,keep in [('original',base),('checked',good&(predicted>=.80))]:
            mask=keep&test
            row=dict(blur=[0,.6,1.2,2.7][i],method=method,all=int(test.sum()),retained=int(mask.sum()),correct=int(y[mask].sum()),coverage=mask.sum()/test.sum(),precision=y[mask].mean() if mask.any() else '')
            print(row);results.append(row)
    write(dst/'calibration.csv',results)
if __name__=='__main__':
    generate();train()
