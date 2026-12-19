"""Generate and validate pair-class logits, keeping class labels out of the model."""
from pathlib import Path
import time,sys,json,argparse
import numpy as np
from network import (FIELDS,ARMS,TRIALS,torch,tensor_maps,restore,setup,path,load_blocks,sha,dump,EPOCHS)

def shuffle_surveys(z):
    # A balanced derangement within each drift, replicate and renderer.
    rng=np.random.default_rng(912406)
    idx=np.arange(len(z['origin']))
    combos=np.column_stack([z[k] for k in ('rep','drift','render')])
    for c in np.unique(combos,axis=0):
        group=np.flatnonzero((combos==c).all(1))
        order=rng.permutation(group)
        idx[order]=np.roll(order,1)
    assert np.all(z['origin']!=z['origin'][idx]) and np.array_equal(np.sort(idx),np.arange(len(idx)))
    return idx

def apply(net,X):
    # Fixed evaluation mode including batch normalisation and dropout.
    assert not net.training
    return torch.cat([net(group.float()) for group in X.split(128)]).detach().cpu().numpy()

def run(a):
    device=setup(a.device)
    d,Y=load_blocks(a.root,a.stage,('survey','target','rep','drift','render','origin'))
    S,T=Y['survey'],Y['target']
    n=4*len(S)
    paired=shuffle_surveys(Y)
    token=sha(a.root/'train'/'complete.json')
    if a.stage=='test':
        assert d['lock_sha256']==sha(a.lock)
        locked=json.loads(a.lock.read_text())
    folder=a.out/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    t0=time.perf_counter()
    for field in FIELDS:
        checks={}
        outputs={}
        for arm in ARMS:
            X=tensor_maps(S,T,arm,field,device)
            XX=tensor_maps(S[paired],T,arm,field,device)
            order=np.random.default_rng(912405).permutation(n)
            perm=torch.from_numpy(order).to(device)
            raws=[];wrong=[]
            if arm=='target':assert torch.equal(X,XX)
            with torch.inference_mode():
                for seed in TRIALS:
                    stem=path(a.models,field,arm,seed)
                    net,info=restore(stem,device)
                    assert (info['arm'],info['seed'],info['field'])==(arm,seed,field)
                    assert info['source']==token and len(info['epochs'])==EPOCHS and info['n']==23040
                    if a.stage=='test':
                        assert locked['models'][stem.name]==info['weights']
                    z=apply(net,X)
                    assert z.shape==(n,4) and np.isfinite(z).all()
                    swapped=apply(net,XX)
                    # Same array of inputs in a different order with no group adjacency.
                    restored=apply(net,X.index_select(0,perm).contiguous(memory_format=torch.channels_last))[np.argsort(order)]
                    delta=float(abs(z-restored).max())
                    changes=int(np.count_nonzero(z.argmax(1)!=restored.argmax(1)))
                    assert delta<3.e-4
                    if arm=='target':assert np.array_equal(z,swapped)
                    checks[stem.name]=dict(weights=info['weights'],max_abs=delta,decision_changes=changes)
                    raws.append(z);wrong.append(swapped)
            outputs[arm]=np.stack(raws)
            outputs[arm+'_swapped']=np.stack(wrong)
            del X,XX
            print('inference',a.stage,field,arm,n,round(time.perf_counter()-t0,1),flush=True)
        dst=folder/(field+'.npz')
        np.savez(dst,**outputs)
        dump(dst.with_suffix('.json'),dict(hash=sha(dst),input=sha(a.root/a.stage/'complete.json'),
                    source=token,stage=a.stage,n=n,field=field,checks=checks,wrong_survey=paired.tolist()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['dev','test'],required=True)
    p.add_argument('--lock',type=Path)
    p.add_argument('--device',default='0')
    run(p.parse_args())
