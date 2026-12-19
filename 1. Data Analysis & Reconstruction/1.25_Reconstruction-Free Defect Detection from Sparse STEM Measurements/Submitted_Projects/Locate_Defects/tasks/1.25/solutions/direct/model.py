"""Dense localization on a randomly sampled grayscale scan."""
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('WSE_DATA', ROOT))
TRAIN=tuple(range(1,64))
VAL=tuple(range(69,83))
TEST=tuple(range(88,108))
RATES=(10,25,50)
def frame(i,root=DATA):
    x=np.array(Image.open(root/f'image/{i}.png'))
    assert x.shape==(1024,1024) and x.dtype==np.uint8
    return x

def labels(i,root=DATA):
    return np.loadtxt(root/f'bbox/{i}.txt',ndmin=2)[:,1:3]*1024

def fixed_mask(i,rate,seed,shape=(1024,1024)):
    # Same permutation for all three budgets. No image, label or split information.
    n=int(np.prod(shape))
    ranks=np.random.default_rng([20261216,seed,i]).permutation(n)
    return (ranks<round(n*rate/100)).reshape(shape)

def observed(x,m):
    # All statistics depend only on sampled sites. Return normalized measured values unchanged.
    z=torch.where(m.bool(),x,0.)
    count=m.sum((2,3),keepdim=True).clamp_min(1.)
    mean=z.sum((2,3),keepdim=True)/count
    z=z-mean*m
    z=z*torch.rsqrt(z.square().sum((2,3),keepdim=True)/count+1.e-5)
    return z

def reconstruct(x,m):
    z=observed(x,m)
    a=torch.arange(-5,6,device=z.device,dtype=z.dtype)
    g=torch.exp(-.5*(a/1.35)**2)
    u=torch.cat((z,m),0)
    u=F.conv2d(u,g.view(1,1,1,-1),padding=(0,5))
    v,w=F.conv2d(u,g.view(1,1,-1,1),padding=(5,0)).chunk(2,0)
    return z+(1-m)*v/w.clamp_min(1.e-6)

def inputs(r,m,aware):
    side=m if aware else m.mean((2,3),keepdim=True).expand_as(m)
    return torch.cat((r,side),1).contiguous(memory_format=torch.channels_last)

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.ModuleList([block(2,16),block(16,32),block(32,64)])
        self.mid=block(64,96)
        self.up=nn.ModuleList([block(160,64),block(96,32),block(48,16)])
        self.head=nn.Conv2d(16,1,1)
        nn.init.constant_(self.head.bias,-3.)
    def forward(self,x):
        skips=[]
        for layer in self.down:
            x=layer(x)
            skips.append(x)
            x=F.max_pool2d(x,2)
        x=self.mid(x)
        for layer,y in zip(self.up,reversed(skips)):
            x=layer(torch.cat((F.interpolate(x,scale_factor=2,mode='nearest'),y),1))
        return self.head(x)

def device_setup():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.29,0)
        torch.backends.cudnn.allow_tf32=True
        return 'cuda'
    return 'cpu'
