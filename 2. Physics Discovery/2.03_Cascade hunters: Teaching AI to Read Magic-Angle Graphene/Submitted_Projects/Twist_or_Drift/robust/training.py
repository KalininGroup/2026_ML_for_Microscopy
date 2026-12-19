"""Small two-dimensional classifier with paired training on fixed or randomized physics.

CUDA graphs capture exactly one statically shaped update. The training data
stay resident on the specified device. Inference uses the same fixed crop and
column normalization. All labels for a reported test come from the separate
scoring script. The memory-efficient CPU path is intended for validation.
"""
from pathlib import Path
import math, sys, json, os, time, argparse, hashlib
import numpy as np
from worlds import ACTUAL, digest, SEED, TRAIN_N, Library, save
import torch
from torch import nn
import torch.nn.functional as F


def read_block(root,stage,fov,i,arm=None):
    base=root/stage/('fov%d'%fov)/('r%03d'%i)
    path=base.with_suffix('.npy')
    meta=json.loads(base.with_suffix('.json').read_text())
    assert meta['rep']==i and meta['seed']==SEED[stage] and meta['fov']==fov
    assert digest(path.read_bytes())==meta['sha256']
    X=np.load(path,allow_pickle=False)
    assert list(X.shape)==meta['shape'] and X.dtype==np.float32 and len(X)==len(meta['jobs'])
    if arm is not None:
        assert stage=='train' and arm in ACTUAL
        ix=[i for i,j in enumerate(meta['jobs']) if j[1]==arm]
        assert [meta['jobs'][i][0] for i in ix]==list(range(86))
        X=X[ix]
    return np.ascontiguousarray(X),meta['sha256']


def normalize(x):
    v=x.float()
    v=v-v.mean(dim=1,keepdim=True)
    return (v*torch.rsqrt(v.square().mean(dim=1,keepdim=True)+1.e-14)).clamp(-8,8).unsqueeze(1)


def layer(inp,out,pool,large=False):
    width=5 if large else 3
    return nn.Sequential(nn.Conv2d(inp,out,width,stride=pool,padding=width//2,bias=False),
                         nn.BatchNorm2d(out),nn.SiLU(),nn.Conv2d(out,out,3,padding=1,bias=False),
                         nn.BatchNorm2d(out),nn.SiLU())


class Classifier(nn.Module):
    def __init__(self,shape):
        super().__init__()
        self.stem=nn.Sequential(layer(1,24,(2,1),True),layer(24,40,2),
                                layer(40,64,2),layer(64,96,2),layer(96,128,2))
        units=128*math.ceil(shape[0]/32)*math.ceil(shape[1]/16)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(units,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),
                                nn.Dropout(.18),nn.Linear(256,86))
    def forward(self,x):
        return self.head(self.stem(x))


def get_device(value):
    if value=='cpu':
        return torch.device('cpu')
    device=torch.device('cuda:'+value)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(.43,device)
    return device


def training_data(a,device):
    X=None
    hashes=[]
    for i in range(a.count):
        batch,sha=read_block(a.root,'train',a.fov,i,a.arm)
        hashes.append(sha)
        view=normalize(torch.from_numpy(batch).to(device))
        if X is None:
            X=torch.empty((a.count*86,)+tuple(view.shape[1:]),device=device,
                          dtype=torch.float16 if device.type=='cuda' else torch.float32,
                          memory_format=torch.channels_last)
        X[86*i:86*(i+1)].copy_(view)
    return X,digest(''.join(hashes).encode())


def training(a):
    device=get_device(a.device)
    gpu=device.type=='cuda'
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    stream=torch.cuda.Stream(device) if gpu else None
    if gpu:
        torch.cuda.set_stream(stream)
        done=torch.cuda.Event(blocking=True)
    X,signature=training_data(a,device)
    shape=list(X.shape[2:])
    net=Classifier(shape).to(device,memory_format=torch.channels_last)
    bs=a.batch
    assert len(X)%bs==0
    steps=len(X)//bs
    coords=Library().labels()
    target=torch.arange(86).repeat(a.count).to(device)
    # The soft target is one hot apart from a small uniform smoothing term.
    prob=.985*F.one_hot(torch.arange(86),86).float()+.015/86.
    separation=torch.tensor(np.abs(coords[:,0,None]-coords[None,:,0])/.02,dtype=torch.float32)
    y=torch.cat((prob,separation),dim=1).to(device)
    lr=torch.tensor(.00025,dtype=torch.float32,device=device)
    opt=torch.optim.AdamW(net.parameters(),lr=lr if gpu else .00025,weight_decay=.012,betas=(.9,.98),
                          fused=gpu,capturable=gpu)
    metrics=torch.zeros(3,device=device)
    ids=torch.arange(bs,device=device)
    scale=64. if gpu else 1.
    def step():
        opt.zero_grad(set_to_none=True)
        obs=X.index_select(0,ids).contiguous(memory_format=torch.channels_last)
        label=target[ids]
        truth=y[label]
        with torch.autocast(device_type=device.type,enabled=gpu,dtype=torch.float16):
            raw=net(obs)
        logp=raw.float().log_softmax(dim=1)
        nll=-(truth[:,:86]*logp).sum(1).mean()
        distance=(truth[:,86:]*logp.exp()).sum(1).mean()
        cost=nll+.20*distance
        (cost*scale).backward()
        if gpu:
            torch._foreach_mul_([p.grad for p in net.parameters()],1./scale)
        opt.step()
        with torch.no_grad():
            metrics[0].add_(nll.detach())
            metrics[1].add_(distance.detach())
            metrics[2].add_((logp.detach().argmax(1)==label).float().mean())

    graph=None
    # Warm-up updates are part of the defined training procedure on both backends.
    for _ in range(4):
        ids.copy_(torch.randperm(len(X),device=device)[:bs])
        step()
    if gpu and not a.eager:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            step()
    print('model',a.arm,a.fov,shape,sum(p.numel() for p in net.parameters()),len(X),'maps',flush=True)
    t0=time.perf_counter()
    epochs=[]
    for epoch in range(a.epochs):
        k=epoch/max(1,a.epochs-1)
        rate=.0022*min(1.,(epoch+1)/3.)*(.02+.98*.5*(1+math.cos(math.pi*k)))
        if gpu:
            lr.fill_(rate)
        else:
            opt.param_groups[0]['lr']=rate
        metrics.zero_()
        order=torch.randperm(len(X),device=device)
        for group in order.split(bs):
            ids.copy_(group)
            if graph is not None:
                graph.replay()
            else:
                step()
        if gpu:
            done.record()
            done.synchronize()
        ee=metrics.detach().cpu().numpy()/steps
        if not np.all(np.isfinite(ee)):
            raise ValueError('Non-finite training loss')
        record=dict(epoch=epoch+1,rate=rate,nll=float(ee[0]),mae_steps=float(ee[1]),train_acc=float(ee[2]))
        epochs.append(record)
        if epoch==0 or (epoch+1)%3==0 or epoch+1==a.epochs:
            print(epoch+1,np.round(ee,5).tolist(),round(time.perf_counter()-t0,1),flush=True)
    elapsed=time.perf_counter()-t0
    # Fingerprint arrays rather than the file format. No full model is needed for the public results.
    a.out.mkdir(exist_ok=True,parents=True)
    stem=a.out/('fov%d_%s_%d'%(a.fov,a.arm,a.seed))
    state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    assert all(np.isfinite(x).all() for x in state.values())
    token=digest(b''.join(k.encode()+v.tobytes() for k,v in state.items()))
    if a.epochs>0:
        np.savez(stem.with_suffix('.npz'),**state)
    info=dict(fov=a.fov,arm=a.arm,seed=a.seed,shape=shape,batch=bs,n_train=len(X),epochs=epochs,
              elapsed_sec=elapsed,source=signature,model_sha256=token,graph=graph is not None,
              backend=torch.cuda.get_device_name(device) if gpu else 'cpu',torch=torch.__version__,
              peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if gpu else None)
    verify=restore(stem,device,info)
    with torch.inference_mode():
        inp=X[:8].float()
        net.eval()
        torch.testing.assert_close(net(inp),verify(inp),atol=2.e-5,rtol=2.e-5)
    save(stem.with_suffix('.json'),info)
    print('complete',stem,info['peak_allocated_bytes'],flush=True)


def restore(stem,device,info=None):
    if info is None:
        info=json.loads(stem.with_suffix('.json').read_text())
    net=Classifier(info['shape'])
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        state={k:data[k] for k in data.files}
        assert digest(b''.join(k.encode()+v.tobytes() for k,v in state.items()))==info['model_sha256']
        net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
    return net.to(device,memory_format=torch.channels_last).eval()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='0')
    p.add_argument('--fov',type=int,required=True,choices=[0,3])
    p.add_argument('--arm',choices=ACTUAL,required=True)
    p.add_argument('--count',type=int,default=TRAIN_N)
    p.add_argument('--epochs',type=int,default=36)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=730801)
    p.add_argument('--eager',action='store_true')
    training(p.parse_args())
