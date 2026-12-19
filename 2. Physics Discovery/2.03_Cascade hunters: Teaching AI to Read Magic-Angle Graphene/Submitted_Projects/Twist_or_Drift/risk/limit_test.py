"""Use fixed calibration and identical random draws across two noise levels."""
from unseen import np,Path,argparse,generate,combinations,BITS,models,setup,sha,dump,json,predict,load
from specialists import SEEDS,new,preprocess,torch,state_hash,apply
from noise_cut import fit

def run(a):
    lock=json.loads((a.out.parent/'noisy/locked.json').read_text())
    assert lock['plan']==sha(Path(__file__).with_name('NOISY.md'))
    assert lock['calibration']==sha(a.out.parent/'binary/scores.npz')
    receipt=sha(a.out.parent/'noisy/locked.json')
    a.out=a.out/a.noise
    a.out.mkdir(exist_ok=True,parents=True)
    if a.noise=='high':
        raw=combinations.exposure
        def noisy(m,p,rng_seed,survey):
            if not survey:
                p=p.copy()
                for key in ('noise_white','noise_floor','noise_pink'):p[key]*=2.5
            return raw(m,p,rng_seed,survey)
        assert generate.__globals__['exposure'] is raw
        combinations.exposure=noisy
    spec=json.loads((a.router/'frozen.json').read_text())
    assert spec['source']==sha(Path(__file__).with_name('specialists.py'))
    assert spec['plan']==sha(Path(__file__).with_name('SPECIALISTS.md'))
    stamp=json.loads((a.last/'locked.json').read_text())
    ref=json.loads(a.lock.read_text())
    assert stamp['parent']==sha(a.lock)
    base,C,data=load(a)
    label=np.array(base['labels'])
    assert len(C)==44
    plan=dict(base,seed=912830,reps=24,calibrated=receipt,noise=a.noise,lock=sha(a.router/'frozen.json'),parent=sha(a.last/'locked.json'),
              classifiers=['frozen','mixed','only','triad'],plan=sha(Path(__file__).with_name('LIMIT.md')))
    doc=a.out/('design%d.json'%a.part)
    if doc.exists():assert json.loads(doc.read_text())==json.loads(json.dumps(plan))
    else:dump(doc,plan)
    dev=setup(a.device)
    nets=[models(dev,a.models,{'weights':ref['previous']})]+[models(dev,a.new/k,ref[k])for k in ('mixed','only')]+[models(dev,a.triad,stamp)]
    routed=[]
    for seed in SEEDS:
        with np.load(a.router/(str(seed)+'.npz'),allow_pickle=False)as f:state=dict(f.items())
        assert state_hash(state)==spec['models'][str(seed)]['weights']
        net=new()
        net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
        routed.append(net.to(dev,memory_format=torch.channels_last).eval())
    for rep in range(a.part,plan['reps'],a.parts):
        file=a.out/('trial%d.npz'%rep)
        if file.exists():continue
        scores=[];extra=[];ctx={};route=[]
        for arm in plan['arms']:
            batch=[r for i,options in C.items()for r in generate(plan['seed'],rep,i,options,data[arm],False)]
            w={k:np.stack([r[k]for r in batch])for k in batch[0]}
            if not ctx:ctx={k:w[k]for k in ('origin','material','drift','render','seeds','rep')}
            assert all(np.array_equal(w[k],v)for k,v in ctx.items())
            assert np.all(abs(label[w['material']]-label[w['origin']][:,None,:])==BITS*combinations.STEP)
            extra.append((w['extent0'][:,None,0]+w['extent'][:,:,0]).astype(int))
            assert np.array_equal(w['survey'],np.repeat(w['survey'][::4],4,axis=0))
            with torch.inference_mode():
                X=preprocess(w['survey'][::4],dev)
                z=np.stack([apply(net,X)for net in routed],axis=1).astype(float)
                assert z.shape==(88,4,3)
                route.append(np.repeat(z,4,axis=0))
            scores.append(np.stack([predict(w['survey'],w['target'],net,dev)[...,0]for net in nets],axis=1))
            print('trial',rep,arm,len(batch)*8,flush=True)
            del w,batch
        del ctx['seeds']
        tmp=file.with_suffix('.partial.npz')
        np.savez(tmp,**ctx,extra=np.stack(extra,axis=1),score=np.stack(scores,axis=1),logit=np.stack(route,axis=1))
        tmp.replace(file)

def collect(root,parts):
    design=(root/'design0.json').read_bytes()
    assert all((root/f'design{j}.json').read_bytes()==design for j in range(parts))
    (root/'design.json').write_bytes(design)
    packs=[]
    for j in range(24):
        with np.load(root/f'trial{j}.npz',allow_pickle=False)as f:packs.append(dict(f.items()))
    np.savez_compressed(root/'scores.npz',**{k:np.concatenate([v[k]for v in packs])for k in packs[0]})
    print("assembled",root)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cube','hf2','hf','new','out','models','lock','triad','last','router'):
        p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--device',default='2')
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument('--noise',choices=['normal','high'],required=True)
    p.add_argument('--collect',action='store_true')
    a=p.parse_args()
    if a.collect:collect(a.out/a.noise,a.parts)
    else:
        assert 0<=a.part<a.parts<=6
        run(a)
