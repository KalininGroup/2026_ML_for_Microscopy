"""Learn which solver produced an observed survey. Uses no target from the same material."""
from measure import (ROOT,Path,setup,sha,dump,json,np,torch,argparse,apply)
from network import Net,nn,normalize,state_hash
from datetime import datetime,timezone
SEEDS=range(912690,912694)
def new():
    net=Net('target')
    net.top[-1]=nn.Linear(256,2)
    return net

def preprocess(x,device):
    assert x.shape==(len(x),161,65)
    a=normalize(torch.from_numpy(x[:,::2,::2].copy()).to(device))
    return a.contiguous(memory_format=torch.channels_last)

def train(a):
    device=setup(a.device)
    root=a.train
    plan=json.loads((root/'design.json').read_text())
    complete=json.loads((root/'complete.json').read_text())
    assert len(complete)==48
    data=[]
    for f,h in sorted(complete.items()):
        assert sha(root/f)==h
        with np.load(root/f,allow_pickle=False)as v:data.append(v['survey'])
    X=preprocess(np.concatenate(data),device)
    y=torch.tensor([v[2]for v in plan['order']],device=device)
    assert len(y)==len(X)==2880 and y.sum().item()==1440
    results={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=new().to(device,memory_format=torch.channels_last)
        optim=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.012,betas=(.9,.98),fused=device.type=='cuda')
        scores=[]
        for epoch in range(32):
            ok=torch.zeros((),device=device)
            for i in torch.randperm(len(X),device=device).split(96):
                optim.zero_grad(set_to_none=True)
                z=model(X.index_select(0,i).contiguous(memory_format=torch.channels_last))
                loss=nn.functional.cross_entropy(z,y[i],label_smoothing=.015)
                loss.backward()
                optim.step()
                ok+=z.detach().argmax(1).eq(y[i]).sum()
            scores.append(float(ok.item()/len(X)))
            if (epoch+1)%8==0:print(seed,epoch+1,scores[-1],flush=True)
        weights={k:v.detach().cpu().numpy()for k,v in model.state_dict().items()}
        assert all(np.isfinite(v).all() for v in weights.values())
        np.savez(a.out/(str(seed)+'.npz'),**weights)
        results[str(seed)]=dict(weights=state_hash(weights),accuracy=scores)
    dump(a.out/'frozen.json',dict(utc=datetime.now(timezone.utc).isoformat(),models=results,
         training=sha(root/'complete.json'),plan=sha(Path(__file__).with_name('ROUTING.md')),source=sha(Path(__file__))))

def infer(a):
    from unseen import load,generate
    from routing_stats import evaluate
    fixed=json.loads((a.out/'frozen.json').read_text())
    assert sha(Path(__file__).with_name('ROUTING.md'))==fixed['plan']
    device=setup(a.device)
    nets=[]
    for seed in SEEDS:
        with np.load(a.out/(str(seed)+'.npz'),allow_pickle=False)as f:state=dict(f.items())
        assert state_hash(state)==fixed['models'][str(seed)]['weights']
        net=new()
        net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
        nets.append(net.to(device,memory_format=torch.channels_last).eval())
    spec,C,data=load(a)
    out=json.loads((a.results/'design.json').read_text())
    assert json.loads(json.dumps(spec))==out
    with np.load(a.results/'scores.npz',allow_pickle=False) as t:
        ids=t['origin'];rep=t['rep'];order=t['render'];targets=t['material']
    parts=[]
    for model in spec['arms']:
        predictions=[]
        for r in range(6):
            w=[u for i,v in C.items()for u in generate(912680,r,i,v,data[model],False)]
            S=np.stack([z['survey']for z in w])
            assert np.array_equal(S,np.repeat(S[::4],4,axis=0))
            assert np.array_equal(ids[rep==r],[i['origin']for i in w])
            assert np.array_equal(order[rep==r],[i['render']for i in w])
            assert np.array_equal(targets[rep==r],[i['material']for i in w])
            X=preprocess(S[::4],device)
            with torch.inference_mode():
                z=np.stack([apply(net,X)for net in nets],axis=1).astype(float)
            predictions.append(z[:,:,1]-z[:,:,0])
        parts.append(np.concatenate(predictions))
        print(model,parts[-1].shape,flush=True)
    np.savez_compressed(a.out/'selector.npz',logit=np.stack(parts,axis=1))
    dump(a.out/'links.json',dict(lock=sha(a.out/'frozen.json'),table=sha(a.results/'scores.npz'),test=sha(a.out/'selector.npz')))
    evaluate(a.out,a.results,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('train','predict'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='2')
    for k in ('cube','hf2','hf','train','lock','results'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='train':
        assert not (a.out/'frozen.json').exists()
        train(a)
    else:infer(a)
