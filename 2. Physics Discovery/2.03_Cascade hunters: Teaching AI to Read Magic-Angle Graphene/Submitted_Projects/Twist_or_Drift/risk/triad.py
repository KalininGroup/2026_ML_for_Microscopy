"""Fixed-count training comparison on known field types, fresh instrument draws."""
from unseen import np,Path,argparse,generate,combinations,BITS,models,setup,sha,dump,json,predict,load
from triad_stats import evaluate
from mixed_network import TRIALS,path,recover
from datetime import datetime,timezone

def freeze(a):
    dev=setup('cpu')
    f=a.out/'locked.json'
    assert not f.exists()
    folder=a.maps/'train'
    note=json.loads((folder/'design.json').read_text())
    assert len(note['order'])==2880 and np.array_equal(np.bincount(note['order']),[960]*3)
    assert note['plan']==sha(Path(__file__).with_name('TRIAD.md'))
    z=dict(source=sha(folder/'complete.json'),weights={},parent=sha(a.lock),plan=note['plan'],
           code=sha(Path(__file__)),evaluation=sha(Path(__file__).with_name('triad_stats.py')))
    for mode in ('local','context'):
        for seed in TRIALS:
            p=path(a.triad,'both33',mode,seed)
            model,info=recover(p,dev)
            assert info['source']==z['source'] and len(info['epochs'])==32
            z['weights']['mixed_'+p.name]=info['weights']
            del model
    assert len(z['weights'])==8
    dump(f,dict(z,utc=datetime.now(timezone.utc).isoformat()))
    print('frozen',sha(f),flush=True)

def test(a):
    rec=a.out/'locked.json'
    stamp=json.loads(rec.read_text())
    assert stamp['code']==sha(Path(__file__)) and stamp['parent']==sha(a.lock)
    assert stamp['evaluation']==sha(Path(__file__).with_name('triad_stats.py'))
    ref=json.loads(a.lock.read_text())
    base,C,data=load(a)
    label=np.array(base['labels'])
    assert len(C)==44
    assert json.loads(json.dumps(base))==json.loads((a.last/'design.json').read_text())
    plan=dict(base,seed=912781,lock=sha(rec),classifiers=['frozen','mixed','only','triad'],plan=stamp['plan'])
    doc=a.out/'design.json'
    if doc.exists():assert json.loads(doc.read_text())==json.loads(json.dumps(plan))
    else:dump(doc,plan)
    dev=setup(a.device)
    nets=[models(dev,a.models,{'weights':ref['previous']})]+[models(dev,a.new/k,ref[k])for k in ('mixed','only')]+[models(dev,a.triad,stamp)]
    packs=[]
    for rep in range(plan['reps']):
        filename=a.out/('trial%d.npz'%rep)
        if not filename.exists():
            scores=[];extra=[];ctx={}
            for arm in plan['arms']:
                batch=[r for i,options in C.items()for r in generate(plan['seed'],rep,i,options,data[arm],False)]
                w={k:np.stack([r[k]for r in batch])for k in batch[0]}
                if not ctx:ctx={k:w[k]for k in ('origin','material','drift','render','seeds','rep')}
                assert all(np.array_equal(w[k],v)for k,v in ctx.items())
                assert np.all(abs(label[w['material']]-label[w['origin']][:,None,:])==BITS*combinations.STEP)
                extra.append((w['extent0'][:,None,0]+w['extent'][:,:,0]).astype(int))
                scores.append(np.stack([predict(w['survey'],w['target'],net,dev)[...,0]for net in nets],axis=1))
                print('trial',rep,arm,len(batch)*8,flush=True)
                del w,batch
            del ctx['seeds']
            tmp=filename.with_suffix('.partial.npz')
            np.savez(tmp,**ctx,extra=np.stack(extra,axis=1),score=np.stack(scores,axis=1))
            tmp.replace(filename)
        with np.load(filename,allow_pickle=False)as f:packs.append(dict(f.items()))
    np.savez_compressed(a.out/'scores.npz',**{k:np.concatenate([v[k]for v in packs])for k in packs[0]})
    evaluate(a.out,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cube','hf2','hf','new','out','models','lock','triad','last','maps'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    p.add_argument('--stage',choices=['freeze','test'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (test if a.stage=='test'else freeze)(a)
