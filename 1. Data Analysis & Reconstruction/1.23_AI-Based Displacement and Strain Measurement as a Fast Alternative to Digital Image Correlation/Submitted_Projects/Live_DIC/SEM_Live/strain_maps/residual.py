"""Shared spatial correction features."""
import cv2 as cv
import torch
from torch import nn
import numpy as np
from motion import moments
from m6.sem_data import ROOT
FILE=ROOT/'data'/'strain_maps'/'correction.npz'


def norm(x):
    return (x-x.mean())/max(x.std(),.01)


def features(a,b,u,cache=None):
    f=(moments(norm(a),norm(b),u,10,window=21) if cache is None else
       cache.moments(cache.normal,norm(b),u,window=21))
    # Differences are relative to the local estimate so a constant shift cancels.
    v=np.pad(u,((1,1),(1,1),(0,0)),mode='edge')
    parts=[f,u-np.round(u)]
    for j in range(3):
        for i in range(3):
            if (i,j)!=(1,1):
                parts.append(v[j:j+len(u),i:i+u.shape[1]]-u)
    return np.concatenate(parts,-1).clip(-3,3).transpose(2,0,1).copy()


def net():
    return nn.Sequential(nn.Conv2d(27,32,1),nn.SiLU(),
                         nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                         nn.Conv2d(32,24,3,padding=1),nn.SiLU(),
                         nn.Conv2d(24,2,1))


class Correction:
    def __init__(self):
        self.model=net().eval()
        with np.load(FILE) as f:
            self.model.load_state_dict({k:torch.from_numpy(f[k]) for k in self.model.state_dict()})
            self.mean,self.std=f['mean'],f['std']

    @torch.inference_mode()
    def __call__(self,a,b,u):
        x=((features(a,b,u)-self.mean)/self.std).clip(-5,5)
        update=self.model(torch.from_numpy(x)[None])[0].numpy().transpose(1,2,0)
        return u+update.clip(-.7,.7)
