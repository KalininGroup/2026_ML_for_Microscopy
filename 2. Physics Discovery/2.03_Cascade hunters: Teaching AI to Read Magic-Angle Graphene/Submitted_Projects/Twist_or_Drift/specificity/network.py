"""Convolutional learning of the type of change, with survey ablations."""
from materials import (FIELDS,GATE_IDS,CLASSES,axes,load_blocks,sha,dump)
from pathlib import Path
import numpy as np
import sys,time,json,math,hashlib,argparse
from training import get_device,layer,torch,nn,F,normalize

ARMS=('local','context','target')
NCHAN={'local':4,'context':8,'target':1}
TRIALS=(821117,821118,821119,821120)
EPOCHS=32
BATCH=192

def wire(arm,field,survey,target):
    # Input stacks contain only observed (voltage by gate) maps.
    # No member of a set of alternatives is accessible to another member.
    x=survey.float()
    y=target.float()
    assert x.shape==(len(y),161,65) and y.shape==(len(x),81,33)
    x=x[:,::2,:]
    if field=='bias33':
        head=x[:,:,:17]
        local=torch.stack((head[:,:,:16],.5*(head[:,:,:16]+head[:,:,1:])),dim=3).flatten(2)
        local=torch.cat((local,head[:,:,16:]),dim=2)
    elif field=='both33':
        local=x[:,:,::2]
    else:raise ValueError(field)
    assert local.shape==y.shape
    f=normalize(y)
    if arm=='target':return f
    m=normalize(local)
    d=f-m
    pair=[m,f,d,torch.abs(d)]
    if arm=='context':
        g=normalize(x[:,:,::2])
        # Odd gate samples of the same survey, with constant extension at right.
        h=normalize(torch.cat((x[:,:,1::2],x[:,:,-1:]),dim=2))
        def logcol(v):
            return normalize(torch.log(torch.maximum(v,(.03*v.mean(dim=1,keepdim=True)).clamp_min(1.e-8))))
        a=logcol(local);b=logcol(y)
        pair+=[g,h,a,b]
    return torch.cat(pair,dim=1)

def tensor_maps(S,T,arm,field,device):
    n=len(S)
    gpu=device.type=='cuda'
    Z=torch.empty((4*n,NCHAN[arm],81,33),dtype=torch.float16 if gpu else torch.float32,
                  memory_format=torch.channels_last,device=device)
    for start in range(0,n,80):
        a,b=start,min(n,start+80)
        s=torch.from_numpy(S[a:b]).to(device).repeat_interleave(4,dim=0)
        t=torch.from_numpy(np.take(T[a:b],GATE_IDS[FIELDS.index(field)],axis=-1)).to(device).reshape(-1,81,33)
        Z[4*a:4*b].copy_(wire(arm,field,s,t))
    assert all(bool(torch.isfinite(zz).all()) for zz in Z.split(256))
    return Z

class Net(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.stem=nn.Sequential(layer(NCHAN[arm],24,(2,1),True),layer(24,40,2),
                                layer(40,64,2),layer(64,96,2),layer(96,128,2))
        self.top=nn.Sequential(nn.Flatten(),nn.Linear(128*3*3,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),
                               nn.Dropout(.18),nn.Linear(256,4))
    def forward(self,x):return self.top(self.stem(x))

def state_hash(state):
    h=hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(np.asarray(state[k]).tobytes())
    return h.hexdigest()

def restore(stem,device):
    info=json.loads(stem.with_suffix('.json').read_text())
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as archive:
        weights=dict(archive.items())
    assert state_hash(weights)==info['weights']
    net=Net(info['arm'])
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return net.to(device,memory_format=torch.channels_last).eval(),info

def path(base,field,arm,seed):
    return base/('%s_%s_%d'%(field,arm,seed))

def setup(tag):
    device=get_device(tag)
    gpu=device.type=='cuda'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if gpu:torch.cuda.set_stream(torch.cuda.Stream(device))
    return device

def train(Z,out,arm,field,seed,dataset,epochs=EPOCHS,eager=False):
    device=Z.device;gpu=device.type=='cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        event=torch.cuda.Event(blocking=True)
    torch.manual_seed(seed)
    n=len(Z)
    assert n%BATCH==0
    net=Net(arm).to(device,memory_format=torch.channels_last)
    steps=n//BATCH
    lr=torch.tensor(.00025,device=device)
    opt=torch.optim.AdamW(net.parameters(),lr=lr if gpu else .00025,weight_decay=.012,betas=(.9,.98),
                          fused=gpu,capturable=gpu)
    metrics=torch.zeros(2,device=device)
    ids=torch.arange(BATCH,device=device)
    scale=64. if gpu else 1.
    labels=torch.eye(4,device=device)*.985+.015/4.
    def step():
        opt.zero_grad(set_to_none=True)
        obs=Z.index_select(0,ids).contiguous(memory_format=torch.channels_last)
        c=ids%4
        with torch.autocast(device_type=device.type,enabled=gpu,dtype=torch.float16):
            raw=net(obs)
        logp=raw.float().log_softmax(dim=1)
        nll=-(labels[c]*logp).sum(1).mean()
        (nll*scale).backward()
        if gpu:torch._foreach_mul_([p.grad for p in net.parameters()],1./scale)
        opt.step()
        with torch.no_grad():
            metrics[0].add_(nll.detach())
            metrics[1].add_((logp.detach().argmax(1)==c).float().mean())
    graph=None
    for _ in range(4):
        ids.copy_(torch.randperm(n,device=device)[:BATCH])
        step()
    if gpu and not eager:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream(device)):step()
    t0=time.perf_counter()
    hist=[]
    for epoch in range(epochs):
        k=epoch/max(1,epochs-1)
        rate=.0022*min(1.,(epoch+1)/3.)*(.02+.98*.5*(1+math.cos(math.pi*k)))
        if gpu:lr.fill_(rate)
        else:opt.param_groups[0]['lr']=rate
        metrics.zero_()
        order=torch.randperm(n,device=device)
        for group in order.split(BATCH):
            ids.copy_(group)
            if graph is not None:graph.replay()
            else:step()
        if gpu:
            event.record();event.synchronize()
        ee=metrics.detach().cpu().numpy()/steps
        assert np.isfinite(ee).all()
        hist.append(dict(epoch=epoch+1,rate=rate,nll=float(ee[0]),acc=float(ee[1])))
        if epoch==0 or (epoch+1)%8==0:print(epoch+1,np.round(ee,4),round(time.perf_counter()-t0,1),flush=True)
    elapsed=time.perf_counter()-t0
    out.mkdir(exist_ok=True,parents=True)
    stem=path(out,field,arm,seed)
    state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    assert all(np.isfinite(v).all() for v in state.values())
    np.savez(stem.with_suffix('.npz'),**state)
    info=dict(field=field,arm=arm,n=n,seed=seed,shape=list(Z.shape[1:]),batch=BATCH,epochs=hist,
              elapsed_sec=elapsed,source=dataset,weights=state_hash(state),graph=graph is not None,
              backend=torch.cuda.get_device_name(device) if gpu else 'cpu',torch=torch.__version__,
              peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if gpu else None)
    dump(stem.with_suffix('.json'),info)
    actual,_=restore(stem,device)
    with torch.inference_mode():
        b=Z[:16].float()
        net.eval()
        torch.testing.assert_close(net(b),actual(b),atol=2.e-5,rtol=2.e-5)
    print('complete',stem,info['weights'],info['peak_allocated_bytes'],flush=True)
    return info

def read_maps(root,probe=False):
    if not probe:
        meta,data=load_blocks(root,'train',('survey','target'))
        token=sha(root/'train'/'complete.json')
    else:
        folder=root/'train'
        files=[folder/('rep%03d.npz'%r) for r in range(4)]
        token=hashlib.sha256(''.join(sha(f) for f in files).encode()).hexdigest()
        data={k:np.concatenate([np.load(f,allow_pickle=False)[k] for f in files]) for k in ('survey','target')}
    return data['survey'],data['target'],token

def run(a):
    device=setup(a.device)
    X,Y,token=read_maps(a.root,a.check)
    if a.check:
        # Literal interpolation and independence from the other targets.
        U=X[:16];V=Y[:16].copy()
        for field in FIELDS:
            S=torch.from_numpy(U)
            T=torch.from_numpy(np.take(V[:,0],GATE_IDS[FIELDS.index(field)],axis=-1))
            for arm in ARMS:
                direct=wire(arm,field,S,T)
                idx=torch.randperm(len(S))
                torch.testing.assert_close(direct[idx],wire(arm,field,S[idx],T[idx]))
                if arm=='target':
                    assert torch.equal(direct,wire(arm,field,torch.zeros_like(S),T))
                else:
                    ref=np.stack([[np.interp(axes(field)[1],axes('wide')[1],row) for row in z[::2]] for z in U])
                    torch.testing.assert_close(direct[:,0],normalize(torch.as_tensor(ref))[:,0],atol=3.e-6,rtol=3.e-6)
        for fused in (True,False):
            Z=tensor_maps(X,Y,'context','bias33',device)
            h=train(Z,a.out/('graph' if fused else 'eager'),'context','bias33',TRIALS[0],token,3,not fused)
            if fused:reference=h['weights']
            elif device.type=='cuda':assert h['weights']==reference
            del Z
        return
    assert len(X)==5760
    for spec in a.jobs:
        field,arm,id_=spec.split(':')
        assert field in FIELDS and arm in ARMS and int(id_) in TRIALS
        stem=path(a.out,field,arm,int(id_))
        if stem.with_suffix('.json').is_file():
            net,info=restore(stem,device)
            assert info['source']==token and len(info['epochs'])==EPOCHS
            del net
            continue
        Z=tensor_maps(X,Y,arm,field,device)
        train(Z,a.out,arm,field,int(id_),token)
        del Z
        if device.type=='cuda':
            import gc
            gc.collect()
            torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--device',required=True)
    p.add_argument('--jobs',nargs='*')
    run(p.parse_args())
