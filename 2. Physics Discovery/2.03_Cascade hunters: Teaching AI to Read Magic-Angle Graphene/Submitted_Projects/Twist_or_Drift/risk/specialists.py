"""Learn which solver produced an observed survey. Uses no target from the same material."""
from measure import (ROOT,Path,setup,sha,dump,json,np,torch,argparse,apply)
from network import Net,nn,normalize,state_hash
from datetime import datetime,timezone
SEEDS=range(912790,912794)
def new():
    net=Net('target')
    net.top[-1]=nn.Linear(256,3)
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
    y=torch.tensor([v for v in plan['order']],device=device)
    assert len(y)==len(X)==2880 and torch.bincount(y).tolist()==[960]*3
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
         training=sha(root/'complete.json'),plan=sha(Path(__file__).with_name('SPECIALISTS.md')),source=sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='2')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    assert not (a.out/'frozen.json').exists()
    train(a)
