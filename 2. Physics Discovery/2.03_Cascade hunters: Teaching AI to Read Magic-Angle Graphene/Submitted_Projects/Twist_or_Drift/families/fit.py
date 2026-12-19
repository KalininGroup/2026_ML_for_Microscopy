"""Leave all training observations of a material family out of one CNN.

The update follows robust/training.py. Here the fixed list of allowed labels
also selects which output coordinates participate in training.
"""
from common import *
from training import torch,nn,F,get_device,read_block,normalize,Classifier,restore
from types import SimpleNamespace
import argparse,math,gc


def training_data(a,device):
    X=None
    hashes=[];selected=0
    for i in range(a.count):
        batch,sha=read_block(a.root,'train',a.fov,i,a.arm)
        view=np.ascontiguousarray(batch[a.keep])
        hashes.append(digest(view.tobytes()))
        z=normalize(torch.from_numpy(view).to(device))
        if X is None:
            X=torch.empty((a.count*len(a.keep),)+tuple(z.shape[1:]),device=device,
                          dtype=torch.float16 if device.type=='cuda' else torch.float32,
                          memory_format=torch.channels_last)
        X[selected:selected+len(z)].copy_(z)
        selected+=len(z)
    assert selected==a.count*len(a.keep)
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
    ids_seen=torch.from_numpy(a.keep.copy()).to(device)
    coords=a.labels[a.keep];classes=len(coords)
    target=torch.arange(classes).repeat(a.count).to(device)
    prob=.985*F.one_hot(torch.arange(classes),classes).float()+.015/classes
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
            raw=net(obs).index_select(1,ids_seen)
        logp=raw.float().log_softmax(dim=1)
        nll=-(truth[:,:classes]*logp).sum(1).mean()
        distance=(truth[:,classes:]*logp.exp()).sum(1).mean()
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
        if epoch+1==a.epochs:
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
    info=dict(fold=a.fold,family=a.family.tolist(),keep=a.keep.tolist(),fov=a.fov,arm=a.arm,seed=a.seed,shape=shape,batch=bs,n_train=len(X),epochs=epochs,
              elapsed_sec=elapsed,source=signature,model_sha256=token,graph=graph is not None,
              backend=torch.cuda.get_device_name(device) if gpu else 'cpu',torch=torch.__version__,
              peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if gpu else None)
    verify=restore(stem,device,info)
    with torch.inference_mode():
        inp=X[:8].float()
        net.eval()
        torch.testing.assert_close(net(inp),verify(inp),atol=2.e-5,rtol=2.e-5)
    save(stem.with_suffix('.json'),info)
    print('complete',stem,round(elapsed,2),info['peak_allocated_bytes'],flush=True)


def train_job(root,out,device,job,labels,families,ids,epochs):
    fold,field,arm,seed=job
    keep=np.flatnonzero(ids!=fold).astype(np.int64)
    assert len(keep)+sum(ids==fold)==86 and not np.isin(keep,np.flatnonzero(ids==fold)).any()
    path=stem(out,*job)
    if path.with_suffix('.json').exists():
        info=json.loads(path.with_suffix('.json').read_text())
        assert info['keep']==keep.tolist() and info['family']==families[fold].tolist()
        assert info['n_train']==len(keep)*TRAIN_N and len(info['epochs'])==epochs
        assert path.with_suffix('.npz').exists()
        return
    a=SimpleNamespace(root=root,out=path.parent,device=device,fov=field,arm=arm,seed=seed,
             count=TRAIN_N,epochs=epochs,batch=128,keep=keep,family=families[fold],labels=labels,fold=fold,eager=False)
    training(a)
    gc.collect()
    torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',required=True)
    p.add_argument('--jobs',required=True)
    p.add_argument('--epochs',type=int,default=36)
    a=p.parse_args()
    labels=Library().labels()
    families,ids=fold_masks(labels)
    for job in json.loads(a.jobs):
        train_job(a.root,a.out,a.device,job,labels,families,ids,a.epochs)
