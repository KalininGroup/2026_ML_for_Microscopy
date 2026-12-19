"""Frozen-model transfer on a third, unseen solver. No network updates."""
from rescue_test import (np,Path,argparse,generate,TheoryCascade,UNIFORM,interpolate,combinations,BITS,
     models,setup,sha,dump,json,Library,predict,add_grid,eligibility,product)
from unseen_stats import evaluate

def load(a):
    rows=list(product((101,103,105,107),range(45,96,10),(75,85)))
    screen={};all_data={}
    for arm,folder in [('LMF',a.cube),('HF2',a.hf2),('HF',a.hf)]:
        assert len(json.loads((folder/'verification.json').read_text()))==48
        lib=Library(names=[])
        source={};seen=set()
        for f in sorted(folder.glob('*/finished.json')):
            d=json.loads(f.read_text())
            pos=rows.index(tuple(round(d[k]*m)for k,m in zip(('theta','eps','w0w1'),(100,10,100))))
            assert pos not in seen;seen.add(pos)
            if arm!='LMF':assert json.loads((f.parent/'projection.json').read_text())['field']==arm
            err=add_grid(lib,f.parent,'gpu')
            z=err or eligibility(lib.items[-1])
            screen.setdefault(str(pos),{})[arm]=z
            if z['eligible']:source[pos]=lib.cascade(len(lib)-1)
        assert len(seen)==48
        all_data[arm]=(source,{i:TheoryCascade(q.w,UNIFORM,*interpolate(q,UNIFORM),q.meta)for i,q in source.items()})
    use=np.array(sorted(set.intersection(*(set(src)for src,_ in all_data.values()))))
    C={int(use[i]):use[t]for i,t in combinations.corners(np.array(rows)[use]).items()}
    assert len(C)>0
    return dict(seed=912680,labels=rows,arms=list(all_data),classifiers=['frozen','mixed','only'],
                reps=6,source=list(C),eligible=use.tolist(),directions=[len(t) for t in C.values()],
                screen=screen,lock=sha(a.lock),plan=sha(Path(__file__).with_name('UNSEEN.md'))),C,all_data

def test(a):
    frozen=json.loads(a.lock.read_text())
    plan,C,data=load(a)
    label=np.array(plan['labels'])
    print('eligible',len(plan['eligible']),'valid',len(C),flush=True)
    file=a.out/'design.json'
    if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(plan))
    else:dump(file,plan)
    dev=setup(a.device)
    nets=[models(dev,a.models,{'weights':frozen['previous']})]+[models(dev,a.new/k,frozen[k])for k in ('mixed','only')]
    packets=[]
    for rep in range(6):
        part=a.out/f'trial{rep}.npz'
        if not part.exists():
            compare=[];extra=[];ref=None
            for field in plan['arms']:
                items=[r for i,options in C.items()for r in generate(912680,rep,i,options,data[field],False)]
                w={k:np.stack([r[k]for r in items])for k in items[0]}
                keys=('origin','material','drift','render','seeds','rep')
                if ref is None:ref={k:w[k]for k in keys}
                assert all(np.array_equal(w[k],ref[k])for k in keys)
                assert np.all(abs(label[w['material']]-label[w['origin']][:,None,:])==BITS*combinations.STEP)
                extra.append((w['extent0'][:,None,0]+w['extent'][:,:,0]).astype(int))
                compare.append(np.stack([predict(w['survey'],w['target'],net,dev)for net in nets],axis=1))
                print('trial',rep,field,len(items)*8,flush=True)
                del w,items
            del ref['seeds']
            tmp=part.with_suffix('.partial.npz')
            np.savez(tmp,**ref,extra=np.stack(extra,axis=1),score=np.stack(compare,axis=1))
            tmp.replace(part)
        with np.load(part,allow_pickle=False)as f:packets.append(dict(f.items()))
    np.savez_compressed(a.out/'scores.npz',**{k:np.concatenate([d[k]for d in packets])for k in packets[0]})
    evaluate(a.out,a.lock,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cube','hf2','hf','new','out','models','lock'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    test(a)
