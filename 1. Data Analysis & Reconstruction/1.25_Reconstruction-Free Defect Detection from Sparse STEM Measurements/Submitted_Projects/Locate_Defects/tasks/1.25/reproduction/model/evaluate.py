"""Use validation once to freeze all settings. Test only reads the lock."""
import sys,time,hashlib,json,os
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
from model import ROOT,VAL,TEST,RATES,frame,labels,fixed_mask,UNet,observed,reconstruct,inputs,device_setup

METHODS=('classical','recon','aware','direct')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def classical(r):
    # WSe2 lattice in train images: one dim central site between three brighter
    # columns; compare with six same-sublattice neighbors and three voids.
    a=torch.arange(-4,5,device=r.device,dtype=r.dtype)
    g=torch.exp(-.5*(a/1.35)**2)
    g=g/g.sum()
    s=F.conv2d(F.conv2d(r,g.view(1,1,1,-1),padding=(0,4)),g.view(1,1,-1,1),padding=(4,0))
    t=F.pad(s,(16,16,16,16),mode='replicate')
    def avg(offsets):
        h,w=s.shape[-2:]
        return sum(t[:,:,16+y:16+y+h,16+x:16+x+w] for x,y in offsets)/len(offsets)
    w=avg([(-9,0),(5,8),(5,-8)])
    void=avg([(9,0),(-5,8),(-5,-8)])
    peers=avg([(0,16),(0,-16),(14,8),(-14,8),(14,-8),(-14,-8)])
    return peers-s+.7*(w-void)

def load(method,step,device):
    if method=='classical':
        return None
    net=UNet()
    net.load_state_dict(torch.load(ROOT/f'{method}-{step}.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()

@torch.no_grad()
def detect(x,m,method,net,device,threshold=-float('inf')):
    # Wall time starts with a sparse-value canvas and known mask in host memory.
    z=torch.as_tensor(x,device=device,dtype=torch.float32)[None,None]
    mask=torch.as_tensor(m,device=device,dtype=torch.float32)[None,None]
    r=observed(z,mask) if method=='direct' else reconstruct(z,mask)
    scores=classical(r) if net is None else net(inputs(r,mask,method in ('aware','direct')))
    _,idx=F.max_pool2d(scores,17,1,8,return_indices=True)
    loc=(idx.flatten()==torch.arange(scores.numel(),device=device)) & (scores.flatten()>=threshold)
    keep=torch.where(loc)[0]
    out=torch.stack([keep%scores.shape[-1]+.5,keep//scores.shape[-1]+.5,scores.flatten()[keep]],1)
    return out.cpu().numpy()

def matches(peaks,truth):
    # 17-wide peak filter guarantees centers >8 px apart (ties go to first).
    # Thus 4-px disks do not intersect, so choosing the nearest label is exact.
    if len(peaks)>1:
        assert cKDTree(peaks[:,:2]).query(peaks[:,:2],k=2)[0][:,1].min()>8
    dist,idx=cKDTree(truth).query(peaks[:,:2])
    return dist<=4,dist,idx
