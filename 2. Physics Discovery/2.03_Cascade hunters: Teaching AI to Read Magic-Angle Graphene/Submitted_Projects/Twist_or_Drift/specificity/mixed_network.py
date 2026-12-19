"""Recognize simultaneous interventions; the four-way models stay immutable."""
from network import (get_device,setup,Net,torch,nn,TRIALS,wire,path,restore,state_hash,
                     NCHAN,BATCH,EPOCHS,sha,dump)
from combinations import BITS,load_data
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from specificity.predict import apply
import numpy as np
from pathlib import Path
import math,sys,subprocess,concurrent.futures,os,time,json,argparse,gc

def images(X,Y,arm,dev):
    n=len(X)
    assert Y.shape==(n,8,81,33)
    Z=torch.empty((8*n,NCHAN[arm],81,33),dtype=torch.float32 if dev.type=='cpu' else torch.float16,
                  memory_format=torch.channels_last,device=dev)
    for start in range(0,n,32):
        i,j=start,min(n,start+32)
        s=torch.from_numpy(X[i:j]).to(dev).repeat_interleave(8,dim=0)
        t=torch.from_numpy(Y[i:j]).to(dev).flatten(0,1)
        Z[8*i:8*j].copy_(wire(arm,'both33',s,t))
    assert all(bool(torch.isfinite(zz).all()) for zz in Z.split(256))
    return Z

def create(arm):
    classifier=Net(arm)
    classifier.top[-1]=nn.Linear(256,8)
    return classifier

def recover(stem,dev):
    info=json.loads(stem.with_suffix('.json').read_text())
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        weights=dict(z.items())
    assert state_hash(weights)==info['weights']
    model=create(info['arm'])
    model.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return model.to(dev,memory_format=torch.channels_last).eval(),info

def fit(Z,stem,arm,seed,token,epochs=EPOCHS,use_graph=True):
    torch.manual_seed(seed)
    n=len(Z);dev=Z.device;cuda=dev.type=='cuda'
    assert n%BATCH==0
    net=create(arm).to(dev,memory_format=torch.channels_last)
    steps=n//BATCH
    lr=torch.tensor(.00025,device=dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr if cuda else .00025,weight_decay=.012,betas=(.9,.98),
                          fused=cuda,capturable=cuda)
    metrics=torch.zeros(2,device=dev)
    ids=torch.arange(BATCH,device=dev)
    scale=64. if cuda else 1.
    labels=torch.eye(8,device=dev)*.985+.015/8.
    def step():
        opt.zero_grad(set_to_none=True)
        obs=Z.index_select(0,ids).contiguous(memory_format=torch.channels_last)
        c=ids%8
        with torch.autocast(device_type=dev.type,enabled=cuda,dtype=torch.float16):
            raw=net(obs)
        logp=raw.float().log_softmax(dim=1)
        nll=-(labels[c]*logp).sum(1).mean()
        (nll*scale).backward()
        if cuda:torch._foreach_mul_([p.grad for p in net.parameters()],1./scale)
        opt.step()
        with torch.no_grad():
            metrics[0].add_(nll.detach())
            metrics[1].add_((logp.detach().argmax(1)==c).float().mean())
    graph=None
    for _ in range(4):
        ids.copy_(torch.randperm(n,device=dev)[:BATCH])
        step()
    if cuda:
        event=torch.cuda.Event(blocking=True)
        if use_graph:
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream(dev)):step()
    t0=time.perf_counter()
    hist=[]
    for epoch in range(epochs):
        k=epoch/max(1,epochs-1)
        rate=.0022*min(1.,(epoch+1)/3.)*(.02+.98*.5*(1+math.cos(math.pi*k)))
        if cuda:lr.fill_(rate)
        else:opt.param_groups[0]['lr']=rate
        metrics.zero_()
        order=torch.randperm(n,device=dev)
        for group in order.split(BATCH):
            ids.copy_(group)
            if graph is not None:graph.replay()
            else:step()
        if cuda:
            event.record();event.synchronize()
        ee=metrics.detach().cpu().numpy()/steps
        assert np.isfinite(ee).all()
        hist.append(dict(epoch=epoch+1,rate=rate,nll=float(ee[0]),acc=float(ee[1])))
        if epoch==0 or (epoch+1)%8==0:print(epoch+1,np.round(ee,4),round(time.perf_counter()-t0,1),flush=True)
    state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    assert all(np.isfinite(v).all() for v in state.values())
    np.savez(stem.with_suffix('.npz'),**state)
    info=dict(field='both33',arm=arm,n=n,seed=seed,shape=list(Z.shape[1:]),batch=BATCH,epochs=hist,
              elapsed_sec=time.perf_counter()-t0,source=token,weights=state_hash(state),graph=graph is not None,
              backend=torch.cuda.get_device_name(dev) if cuda else 'cpu',torch=torch.__version__)
    dump(stem.with_suffix('.json'),info)
    actual,_=recover(stem,dev)
    with torch.inference_mode():
        b=Z[:16].float()
        net.eval()
        torch.testing.assert_close(net(b),actual(b),atol=2.e-5,rtol=2.e-5)
    print('complete',stem,info['weights'],flush=True)
    return info

def arrays(a):
    if a.stage=='check':
        paths=[a.root/'train'/('rep%03d.npz'%i) for i in range(2)]
        values=[]
        for name in ('survey','target'):
            values.append(np.concatenate([np.load(x,allow_pickle=False)[name] for x in paths]))
        return values[0],values[1],sha(paths[0])
    _,data=load_data(a.root,a.stage,('survey','target'))
    return data['survey'],data['target'],sha(a.root/a.stage/'complete.json')

def run(a):
    dev=setup(a.device)
    X,Y,token=arrays(a)
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='check':
        Z=images(X,Y,'context',dev)
        for use in (True,False):
            r=fit(Z,a.out/('graph' if use else 'eager'),'context',TRIALS[0],token,3,use)
            if use:stamp=r['weights']
            else:assert stamp==r['weights']
        return
    if a.stage=='train':
        assert len(X)==2880
        for arm in ('local','context'):
            Z=images(X,Y,arm,dev)
            for i,seed in enumerate(TRIALS):
                if (i+(arm=='context'))%a.parts!=a.index:continue
                dst=path(a.out,'both33',arm,seed)
                if dst.with_suffix('.json').exists():
                    net,info=recover(dst,dev)
                    assert info['source']==token and len(info['epochs'])==EPOCHS
                    del net
                    continue
                fit(Z,dst,arm,seed,token)
                gc.collect()
                if dev.type=='cuda':torch.cuda.empty_cache()
            del Z
        return
    predictions={};checks={}
    orders=np.random.default_rng(912426).permutation(len(X)*8)
    idx=torch.from_numpy(orders).to(dev)
    frozen=json.loads(a.single_lock.read_text())['models']
    if a.stage=='test':
        assert sha(a.lock)==json.loads((a.root/a.stage/'design.json').read_text())['lock']
        locked=json.loads(a.lock.read_text())
    with torch.inference_mode():
        for arm in ('local','context'):
            Z=images(X,Y,arm,dev)
            for kind in ('mixed','single'):
                all_seeds=[]
                for seed in TRIALS:
                    stem=path(a.out if kind=='mixed' else a.single,'both33',arm,seed)
                    net,info=(recover if kind=='mixed' else restore)(stem,dev)
                    k=kind+'_'+stem.name
                    if kind=='single':assert info['weights']==frozen[stem.name]
                    else:assert info['source']==sha(a.root/'train'/'complete.json')
                    if a.stage=='test':assert locked['weights'][k]==info['weights']
                    y=apply(net,Z)
                    trial=apply(net,Z.index_select(0,idx).contiguous(memory_format=torch.channels_last))[np.argsort(orders)]
                    delta=float(abs(trial-y).max());assert delta<3.e-4
                    checks[k]=dict(hash=info['weights'],max_abs=delta,changed=int((y.argmax(1)!=trial.argmax(1)).sum()))
                    all_seeds.append(y)
                predictions[kind+'_'+arm]=np.stack(all_seeds)
            del Z
    dst=a.out/(a.stage+'_logits')
    np.savez(dst.with_suffix('.npz'),**predictions)
    dump(dst.with_suffix('.json'),dict(checks=checks,input=token,output=sha(dst.with_suffix('.npz'))))
    print('checked',len(checks),'classifiers on',len(X)*8,'pairs each')

def launch(a):
    devices=a.devices.split(',')
    a.out.mkdir(exist_ok=True,parents=True)
    def worker(t):
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--stage','train','--device',devices[t],
                 '--root',str(a.root),'--out',str(a.out),'--parts',str(len(devices)),'--index',str(t)]
        with (a.out/('device'+devices[t]+'.log')).open('a') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker,range(len(devices))))
    assert len(list(a.out.glob('both33_*.json')))==8
    print('Eight networks trained')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['check','launch','train','dev','test'],required=True)
    p.add_argument('--single',type=Path)
    p.add_argument('--single-lock',type=Path)
    p.add_argument('--lock',type=Path)
    p.add_argument('--device',default='2')
    p.add_argument('--devices',default='1,2')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    args=p.parse_args()
    if args.stage=='launch':launch(args)
    else:run(args)
