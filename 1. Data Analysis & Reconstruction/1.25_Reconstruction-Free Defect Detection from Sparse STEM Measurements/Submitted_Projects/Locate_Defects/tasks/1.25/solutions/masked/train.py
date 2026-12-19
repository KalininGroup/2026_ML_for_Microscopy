import os,time,sys,hashlib
import numpy as np
import torch
import torch.nn.functional as F
from model import ROOT,TRAIN,frame,labels,UNet,inputs,reconstruct,device_setup

def target(xy):
    out=np.zeros((1024,1024),np.float32)
    for x,y in xy:
        a,b=int(x),int(y)
        patch=np.s_[max(0,b-6):b+7,max(0,a-6):a+7]
        yy,xx=np.ogrid[patch]
        h=np.exp(-((xx+.5-x)**2+(yy+.5-y)**2)/(2*1.6**2))
        np.maximum(out[patch],h[:out[patch].shape[0],:out[patch].shape[1]],out=out[patch])
    return out

def train(method,data,device,steps,batch):
    torch.manual_seed(125)
    model=UNet().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001,fused=device=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=steps,pct_start=.08)
    gen=torch.Generator(device=device).manual_seed(15125)
    pix=torch.arange(128,device=device)
    weights=torch.tensor([16.],device=device)
    rates=torch.tensor([.1,.25,.25,.5],device=device)[torch.arange(batch,device=device)%4,None,None,None]
    print('start',method,'params',sum(p.numel() for p in model.parameters()),'steps',steps,'batch',batch,flush=True)
    t0=time.monotonic()
    losses=[]
    for step in range(1,steps+1):
        ids=torch.randint(len(data),(batch,1,1),generator=gen,device=device)
        uv=torch.randint(897,(2,batch,1,1),generator=gen,device=device)
        crop=data[ids,uv[0]+pix[:,None],uv[1]+pix].permute(0,3,1,2)
        x,y=crop.split(1,1)
        m=(torch.rand(x.shape,generator=gen,device=device)<rates).float()
        r=reconstruct(x,m)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
            l=model(inputs(r,m,method=='aware'))
        loss=F.binary_cross_entropy_with_logits(l.float(),y,pos_weight=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.detach())
        if step in (1,50,100) or step%250==0 or step==steps:
            value=torch.stack(losses).mean().item()
            assert np.isfinite(value)
            print(method,step,'loss',round(value,6),'sec',round(time.monotonic()-t0,2),'MiB reserved',torch.cuda.max_memory_reserved()//2**20,flush=True)
            losses=[]
        if step in (steps//3,2*steps//3,steps):
            torch.save(model.state_dict(),ROOT/f'{method}-{step}.pt')
if __name__=='__main__':
    device=device_setup()
    print('train PID',os.getpid(),device,torch.__version__,flush=True)
    data=torch.from_numpy(np.stack([np.stack((frame(i),target(labels(i))),-1) for i in TRAIN])).to(device)
    for method in ('recon','aware'):
        train(method,data,device,int(sys.argv[1]),16 if device=='cuda' else 4)
