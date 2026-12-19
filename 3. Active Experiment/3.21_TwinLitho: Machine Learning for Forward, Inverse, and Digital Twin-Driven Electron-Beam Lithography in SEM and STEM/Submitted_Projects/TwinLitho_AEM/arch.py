import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from twinlitho import Process,TwinLitho,gaussian

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a,self.b,self.c=block(1,8),block(8,16),block(16,32)
        self.d,self.e=block(48,16),block(24,8)
        self.out=nn.Conv2d(8,1,1)
        nn.init.constant_(self.out.bias,-2)
    def forward(self,x):
        a=self.a(x)
        b=self.b(F.max_pool2d(a,2))
        c=self.c(F.max_pool2d(b,2))
        d=self.d(torch.cat((b,F.interpolate(c,scale_factor=2)),1))
        e=self.e(torch.cat((a,F.interpolate(d,scale_factor=2)),1))
        return self.out(e)

def expose(x,p):
    core,gain,dx,dy=p
    def blur(s):
        k=x.new_tensor(gaussian(float(s)/.5)).view(1,1,1,-1)
        n=k.shape[-1]//2
        return F.conv2d(F.conv2d(x,k,padding=(0,n)),k.transpose(2,3),padding=(n,0))
    z=.82*blur(core)+.18*blur(13)
    i,j=5-int(dy),5-int(dx)
    return float(gain)*F.pad(z,(5,5,5,5))[:,:,i:i+80,j:j+80]


