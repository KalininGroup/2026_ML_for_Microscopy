import numpy as np
import cv2 as cv
import torch
from torch import nn
from b2.model import ROOT,B2,Correction,context,extend,bounded

DATA=ROOT/'data'/'b3'
OUT=ROOT/'review'/'b3'
FILE=DATA/'localization.npz'


def net(n,out=2):
    return nn.Sequential(nn.Conv2d(n,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                         nn.Conv2d(32,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,out,1))


def unpack(path,n,out=2):
    model=net(n,out).eval()
    with np.load(path) as d:
        model.load_state_dict({k:torch.from_numpy(d[k]) for k in model.state_dict()})
        return model,d['mean'],d['std']


@torch.inference_mode()
def infer(head,f):
    model,mean,std=head
    x=((f-mean)/std).clip(-6,6)
    return model(torch.from_numpy(x)[None])[0].numpy().transpose(1,2,0)


@torch.inference_mode()
def evidence(old,a,b,u,ref=None):
    u=extend(u,b.shape)
    prior,f=context(a,b,u,ref)
    v=bounded(u,prior,infer((old.net,old.mean,old.std),f))
    # Keep the original sharper estimates in well-correlated regions.
    corr=cv.blur(f[17],(3,3))
    weight=np.clip((corr-.68)/.25,0,1)[...,None]
    base=v+weight*(u-v)
    parts=[f,(v-prior).transpose(2,0,1),(u-v).transpose(2,0,1)]
    return base,np.concatenate(parts),v


class Update:
    def __init__(self):
        self.old=Correction()
        self.head=unpack(FILE,38)

    def __call__(self,a,b,u,reference=None):
        base,f,_=evidence(self.old,a,b,u,reference)
        delta=infer(self.head,f)
        return base+.15*np.tanh(delta/.15)


class B3(B2):
    def __init__(self):
        from strain_maps.fields import StrainEstimator
        self.base=StrainEstimator('B')
        self.update=Update()
