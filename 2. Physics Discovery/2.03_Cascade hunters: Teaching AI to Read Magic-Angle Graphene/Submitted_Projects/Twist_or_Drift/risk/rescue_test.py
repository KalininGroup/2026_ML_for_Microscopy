"""Freeze and evaluate the retrained classifiers on an independent HF2 lattice."""
from domains import (np,Path,argparse,generate,TheoryCascade,UNIFORM,interpolate,combinations,BITS,
     models,setup,sha,dump,json,Library,predict,sys,ROOT,torch)
from materials import add_grid,eligibility
from mixed_network import TRIALS,path,recover
from rescue_stats import measure
from itertools import product
from datetime import datetime,timezone

def finalize(a):
    old=json.loads(a.lock.read_text())
    info=dict(previous=old['weights'],plan=sha(Path(__file__).with_name('RESCUE.md')))
    device=setup('cpu')
    for key in ('mixed','only'):
        source=a.maps/key/'train'
        info[key]={'weights':{},'source':sha(source/'complete.json'),'design':sha(source/'design.json')}
        for mode,seed in product(('local','context'),TRIALS):
            stem=path(a.new/key,'both33',mode,seed)
            net,card=recover(stem,device)
            assert card['source']==info[key]['source'] and len(card['epochs'])==32
            info[key]['weights']['mixed_'+stem.name]=card['weights']
            del net
        assert len(info[key]['weights'])==8
    assert info['mixed']['source']!=info['only']['source']
    assert info['mixed']['design']==info['only']['design']
    stamp=a.out/'locked.json'
    if stamp.exists():
        orig=json.loads(stamp.read_text());orig.pop('utc')
        assert info==orig
    else:
        info['utc']=datetime.now(timezone.utc).isoformat()
        dump(stamp,info)
    print(sha(stamp),flush=True)

def catalogue(a):
    labels=list(product((101,103,105,107),range(45,96,10),(75,85)))
    lib=Library(names=[])
    sources={};screen={}
    for arm,folder in [('LMF',a.cube),('HF2',a.hf2)]:
        assert len(json.loads((folder/'verification.json').read_text()))==48
        data={};seen=set()
        for f in sorted(folder.glob('*/finished.json')):
            d=json.loads(f.read_text())
            pos=labels.index(tuple(round(d[k]*m)for k,m in zip(('theta','eps','w0w1'),(100,10,100))))
            assert pos not in seen;seen.add(pos)
            if arm=='HF2':assert json.loads((f.parent/'projection.json').read_text())['field']==arm
            err=add_grid(lib,f.parent,'gpu')
            row=err or eligibility(lib.items[-1])
            screen.setdefault(str(pos),{})[arm]=row
            if row['eligible']:data[pos]=lib.cascade(len(lib)-1)
        assert len(seen)==48
        uni={i:TheoryCascade(q.w,UNIFORM,*interpolate(q,UNIFORM),q.meta) for i,q in data.items()}
        sources[arm]=(data,uni)
    selected=np.array(sorted(set(sources['LMF'][0])&set(sources['HF2'][0])))
    C=combinations.corners(np.array(labels)[selected])
    C={int(selected[i]):selected[v]for i,v in C.items()}
    plan=dict(seed=912621,labels=labels,arms=['LMF','HF2'],classifiers=['frozen','mixed','only'],
       reps=6,source=list(C),eligible=selected.tolist(),directions=[len(x)for x in C.values()],
       screen=screen,lock=sha(a.out/'locked.json'))
    assert len(C)>0
    return plan,C,sources

def test(a):
    frozen=json.loads((a.out/'locked.json').read_text())
    assert frozen['previous']==json.loads(a.lock.read_text())['weights']
    design,C,data=catalogue(a)
    label=np.array(design['labels'])
    print('eligible',len(design['eligible']),'valid',len(C),flush=True)
    dump(a.out/'design.json',design)
    dev=setup(a.device)
    nets=[models(dev,a.models,{'weights':frozen['previous']})]+[models(dev,a.new/k,frozen[k])for k in ('mixed','only')]
    packets=[]
    for rep in range(6):
        part=a.out/f'trial{rep}.npz'
        if not part.exists():
            compare=[];extra=[];ref=None
            for field in design['arms']:
                items=[r for i,options in C.items()for r in generate(912621,rep,i,options,data[field],False)]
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
    measure(a.out,False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('freeze','test'),required=True)
    for k in ('cube','hf2','new','out','maps','models','lock'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='freeze':finalize(a)
    else:test(a)
