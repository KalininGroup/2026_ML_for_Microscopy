"""Train two subpixel heads from separate scene seeds, including actual cold starts."""
import argparse
import torch
import torch.nn as nn
from synthetic import Case,render,np,cv
from motion import Encoder,lk_seed,normalize,moments,resize_grid,WEIGHTS


def random_case(r,i,seed,size=160):
    m=r.choice(['translation']*3+['rotation','stretch','bend','neck','band','wave','cut','cut'])
    amplitude={'stretch':r.uniform(-.035,.04),'wave':r.uniform(.1,1.3)}.get(m,r.uniform(.25,7))
    angle=r.uniform(-.08,.08) if m=='rotation' else r.uniform(-1.55,1.55)
    u,v=r.uniform(-1,1,2)*[.75,4,19,30][i%4]
    artifact=r.choice(['none']*7+['noise','light','blur','loss','line','scan'])
    return Case(seed,m,r.choice(['spots','grid']),size,float(u),float(v),angle,amplitude,
                r.uniform(-5,5),r.uniform(22,80) if m=='wave' else r.uniform(2,18),
                r.uniform(.65,1.5),r.uniform(.001,.022),artifact,
                r.uniform(-18,18),float(r.choice([.2,1.])))


def save(model,name):
    arrays={}
    for i,layer in enumerate(model[::2]):
        arrays['w'+str(i)]=layer.weight.detach().cpu().numpy()
        arrays['b'+str(i)]=layer.bias.detach().cpu().numpy()
    np.savez(WEIGHTS/(name+'.npz'),**arrays)


def fit(data,name,steps):
    x,y=torch.from_numpy(np.concatenate(data)).split([9,2],dim=1)
    net=nn.Sequential(nn.Linear(9,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for i in range(steps):
        if i in (steps*7//10,steps*9//10):
            opt.param_groups[0]['lr']*=.25
        ix=torch.randint(len(x),(1024,))
        pred=net(x[ix])
        loss=((pred-y[ix]).square()+.00001).sqrt().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i%500==0 or i==steps-1:
            print(name,len(x),i,float(loss.detach()),flush=True)
    save(net,name)


def train(count,steps):
    torch.manual_seed(1617)
    torch.set_num_threads(3)
    cv.setNumThreads(2)
    r=np.random.default_rng(1286)
    encoder=Encoder()
    data={'A':[],'B':[]}
    for i in range(count):
        c=random_case(r,i,100000+i)
        d=render(c)
        a,b=normalize(d['ref']),normalize(d['cur'])
        pitch=5
        gt=d['uv'][::pitch,::pitch].copy()
        gt[...,0]+=d['acquisition_dx'][::pitch,::pitch]
        ok=d['visible'][::pitch,::pitch].copy()
        ok[:3]=ok[-3:]=False
        ok[:,:3]=ok[:,-3:]=False
        for mode in data:
            if mode=='A':
                coarse=lk_seed(a,b)
            else:
                coarse=encoder.match(encoder.encode(a),encoder.encode(b))
            for seed in [resize_grid(coarse,16,a.shape,pitch),gt+r.uniform(-1,1,2).astype('f')*[.12,.6,1.8,2.4][i%4]]:
                err=gt-seed
                valid=ok & (np.linalg.norm(err,axis=-1)<4)
                z=moments(a,b,seed,pitch)
                data[mode].append(np.concatenate([z[valid],err[valid]],-1))
        if i%80==0:
            print('rendered',i,flush=True)
    for mode,samples in data.items():
        fit(samples,'residual_'+mode,steps)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=540)
    p.add_argument('--steps',type=int,default=3500)
    opts=p.parse_args()
    train(opts.count,opts.steps)
