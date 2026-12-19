"""Train B's Siamese coarse matching encoder. No classical solver or flow labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
def train(device,steps):
    torch.manual_seed(9456)
    torch.set_num_threads(4)
    model=nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.SiLU(),
                        nn.Conv2d(16,24,5,padding=2),nn.SiLU(),
                        nn.Conv2d(24,32,5,padding=2)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    batch=12
    y,x=torch.meshgrid(torch.arange(56,device=device),torch.arange(56,device=device),indexing='ij')
    q=(torch.stack((x,y),-1).float()-27.5)/27.5
    def rand(*shape):
        return torch.rand(batch,*shape,device=device)
    for k in range(steps):
        # Images are already at quarter scale. Each feature must discriminate
        # its shifted partner against all the distractors in the target frame.
        noise=torch.randn(batch,1,56,56,device=device)
        noise=F.avg_pool2d(noise,1+2*(k%3),1,padding=k%3)
        theta=rand(1,1)*6.28
        period=rand(1,1)*5+3
        s=(x*theta.cos()+y*theta.sin())*6.28/period
        t=(-x*theta.sin()+y*theta.cos())*6.28/period
        lines=(torch.cos(s).maximum(torch.cos(t))*4-4).exp()
        texture=noise+lines[:,None]*rand(1,1,1)*1.8
        texture=(texture-texture.mean((2,3),keepdim=True))/texture.std((2,3),keepdim=True)
        shift=(rand(1,1,2)-.5)*16
        shear=(rand(2,2)-.5)*.09
        uv=shift+(q.reshape(1,-1,2)@shear).reshape(batch,56,56,2)*27.5
        a=F.grid_sample(texture,q+uv/27.5,mode='bicubic',align_corners=True)
        inp=torch.cat([a,texture])
        inp=inp+torch.randn_like(inp)*.08
        f,g=F.normalize(model(inp),dim=1).chunk(2)
        f=f[:,:,15:41:3,15:41:3].flatten(2)
        pos=((q*27.5+27.5)+uv)[:,15:41:3,15:41:3].reshape(batch,-1,2)
        scores=(f.transpose(1,2)@g.flatten(2))*28
        label=(pos.round().long()*torch.tensor([1,56],device=device)).sum(-1)
        loss=F.cross_entropy(scores.flatten(0,1),label.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k%100==0 or k==steps-1:
            print(k,float(loss.detach()),float((scores.argmax(-1)==label).float().mean()),flush=True)
    (ROOT/'weights').mkdir(exist_ok=True)
    np.savez(ROOT/'weights'/'metric.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps',type=int,default=800)
    args=parser.parse_args()
    train(args.device,args.steps)
