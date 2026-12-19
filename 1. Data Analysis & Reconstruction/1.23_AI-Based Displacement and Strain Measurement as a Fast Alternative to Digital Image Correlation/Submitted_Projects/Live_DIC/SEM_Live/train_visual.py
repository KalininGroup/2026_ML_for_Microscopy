"""Train only on generated textures. Select the threshold on a separate synthetic split."""
import cv2 as cv,numpy as np,torch
from semlive.visual import features,network,WEIGHTS
from s1.scenes import texture,TEXTURES
from torch.nn.functional import binary_cross_entropy_with_logits
Y,X=np.indices((128,128),dtype='f')-64

def scene(seed):
    r=np.random.default_rng(seed)
    u=r.uniform
    if seed%3==0:
        z=cv.GaussianBlur(r.standard_normal(X.shape,dtype='f'),(0,0),u(.55,1.9))
        s=((z/z.std()-u(.3,1.35))*2+.5).clip(0,1)
        bg=u(.32,.95)
        a=bg*(1-s)+u(.01,.12)*s
    elif r.random()<.62:
        a=texture(r,r.choice(TEXTURES))[64:192,64:192]
        a=u(.04,.25)+a*u(.42,.85)
    else:
        z=cv.GaussianBlur(r.standard_normal(X.shape,dtype='f'),(0,0),u(.55,2.4))
        s=(z/z.std()-u(.15,1.3)).clip(0,1)
        a=u(.12,.37)+s*u(.18,.62)
        if r.random()<.35:a=.85-a
    a+=u(-.12,.12)*X/64
    if r.random()<.3:
        cv.circle(a,(int(u(0,128)),int(u(0,128))),int(u(3,27)),u(.02,.36),-1)
    target=np.zeros_like(X)
    if r.random()<.71:
        angle=u(0,np.pi)
        t=X*np.cos(angle)+Y*np.sin(angle)
        d=X*np.sin(angle)-Y*np.cos(angle)-u(-24,24)
        rough=u(.08,.55) if seed%3==0 else u(.2,1.08)
        for period,amp in [(33,5),(9,2.5),(3,.9)]:
            d+=np.interp(t,np.arange(-100,101,period),r.normal(0,rough*amp,len(np.arange(-100,101,period))))
        width=u(1.25,4) if seed%3==0 else np.exp(u(np.log(1.1),np.log(19)))
        half=width*.5*np.sqrt(np.clip(1-((t-u(-22,22))/u(32,132))**2,0,1))
        half*=1+.17*np.sin(t/u(3,18))
        edge=abs(d)-half
        target=np.minimum(np.clip(.5-edge,0,1),2*half)
        a+=u(0,.15)*np.exp(-((edge-1)/1.4)**2)*(half>0)
        inside=min(u(.005,.145),np.mean(a)*.5)
        a=a*(1-target)+target*inside
    a=cv.GaussianBlur(a,(0,0),u(.3,.85) if seed%3==0 else u(.33,1.3))
    a+=r.normal(0,u(.004,.04),a.shape)
    return (a*255).clip(0,255).astype('u1'),target>.45

def batch(start,n):
    x=[];y=[]
    for i in range(start,start+n):
        a,b=scene(i)
        x.append(features(a));y.append(b[::2,::2])
    return torch.from_numpy(np.stack(x)).permute(0,3,1,2),torch.tensor(np.stack(y),dtype=torch.float32)[:,None]

if __name__=='__main__':
    torch.manual_seed(718);torch.set_num_threads(4);cv.setNumThreads(1)
    m=network()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    x,y=batch(718000,1440)
    a,b=batch(720000,160)
    best=0
    for epoch in range(18):
        if epoch==14:opt.param_groups[0]['lr']=.001
        for ids in torch.randperm(len(x)).split(24):
            logits=m(x[ids].contiguous(memory_format=torch.channels_last))
            p=logits.sigmoid();t=y[ids]
            loss=binary_cross_entropy_with_logits(logits,t,pos_weight=torch.tensor(3.))+1-2*(p*t).sum()/(p.sum()+t.sum()+1)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            p=torch.cat([m(g).sigmoid() for g in a.split(16)])
            def score(v):
                q=p>=v
                tp=(q*b).sum().item()
                return 2*tp/(q.sum().item()+b.sum().item()+1),v
            f,cut=max(score(v) for v in [.35,.5,.65,.8,.9])
            print(epoch,f,cut,flush=True)
            if f>best:
                best=f
                np.savez(WEIGHTS,cut=cut,epoch=epoch,validation_dice=f,**{k:v.numpy() for k,v in m.state_dict().items()})

