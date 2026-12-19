"""Fit and evaluate the effect of exposing a detector to the reversed path."""
from path_train import np,Path,argparse,sha,dump,json,time,split,generate,combinations
from domains import predict,setup,models,BITS
from mixed_network import TRIALS,path,recover
from datetime import datetime,timezone
from path_stats import measure

BANKS=['reference','adapted']

def freeze(a):
    dev=setup('cpu')
    f=a.out/'locked.json'
    assert not f.exists()
    tags={}
    for bank in BANKS:
        folder=a.maps/bank/'train'
        note=json.loads((folder/'design.json').read_text())
        order=np.array(note['order'])
        assert len(order)==2880 and np.array_equal(np.bincount(order[:,2]*8+order[:,3]),[180]*16)
        assert note['plan']==sha(Path(__file__).with_name('MIXPATH.md'))
        tag=tags[bank]=dict(source=sha(folder/'complete.json'),weights={},design=sha(folder/'design.json'))
        for mode in ('local','context'):
            for seed in TRIALS:
                p=path(a.new/bank,'both33',mode,seed)
                model,info=recover(p,dev)
                assert info['source']==tag['source'] and len(info['epochs'])==32
                tag['weights']['mixed_'+p.name]=info['weights']
                del model
        assert len(tag['weights'])==8
    assert tags['adapted']['design']==tags['reference']['design']
    dump(f,dict(banks=tags,plan=note['plan'],code=sha(Path(__file__)),
                evaluation=sha(Path(__file__).with_name('path_stats.py')),utc=datetime.now(timezone.utc).isoformat()))
    print('frozen',sha(f),flush=True)

def test(a):
    file=a.out/'locked.json'
    fixed=json.loads(file.read_text())
    assert fixed['code']==sha(Path(__file__)) and fixed['evaluation']==sha(Path(__file__).with_name('path_stats.py'))
    meta,_,C,data=split(a)
    ref=json.loads((a.maps/'adapted/train/design.json').read_text())
    assert all(meta[k]==ref[k]for k in meta)
    d=dict(meta,seed=912811,reps=6,source=list(C),arms=['U0','DA'],banks=BANKS,lock=sha(file))
    label=np.array(meta['labels'])
    dest=a.out/'design.json'
    if dest.exists():assert d==json.loads(dest.read_text())
    else:dump(dest,d)
    dev=setup(a.device)
    nets=[models(dev,a.new/k,fixed['banks'][k])for k in BANKS]
    packs=[]
    for rep in range(6):
        part=a.out/f'trial{rep}.npz'
        if not part.exists():
            ctx={};base=None;compare=[];extra=[]
            for field in ['UA']+d['arms']:
                rows=[r for i,options in C.items()for r in generate(d['seed'],rep,i,options,data[field],False)]
                w={k:np.stack([r[k]for r in rows])for k in rows[0]}
                if base is None:
                    assert field=='UA'
                    base=w['survey']
                    ctx={k:w[k]for k in ('origin','material','drift','render','seeds','rep','extent0','extent')}
                    continue
                assert all(np.array_equal(w[k],ctx[k])for k in ctx)
                assert np.all(abs(label[w['material']]-label[w['origin']][:,None,:])==BITS*combinations.STEP)
                extra.append((ctx['extent0'][:,None,0]+w['extent'][:,:,0]).astype(int))
                compare.append(np.stack([predict(base,w['target'],net,dev)[...,0] for net in nets],axis=1))
                print('trial',rep,field,len(rows)*8,flush=True)
                del w,rows
            del ctx['extent0'],ctx['extent'],ctx['seeds'],base
            tmp=part.with_suffix('.partial.npz')
            np.savez(tmp,**ctx,extra=np.stack(extra,axis=1),score=np.stack(compare,axis=1))
            tmp.replace(part)
        with np.load(part,allow_pickle=False)as f:packs.append(dict(f.items()))
    np.savez_compressed(a.out/'scores.npz',**{k:np.concatenate([d[k]for d in packs])for k in packs[0]})
    measure(a.out,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('thermal','grid','source','cuts','lock','out','maps','new'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    p.add_argument('--stage',choices=['freeze','test'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (test if a.stage=='test'else freeze)(a)
