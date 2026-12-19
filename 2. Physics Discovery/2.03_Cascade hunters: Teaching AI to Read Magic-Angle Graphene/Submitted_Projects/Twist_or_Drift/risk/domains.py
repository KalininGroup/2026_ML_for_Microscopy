"""Check the frozen mixed classifier across solver fields at fixed coordinates."""
from measure import (ROOT,Path,sys,models,setup,sha,dump,json,np,generate,TheoryCascade,UNIFORM,
                     interpolate,combinations,BITS,images,apply,torch,logsumexp,argparse)
sys.path.insert(0,str(ROOT/'interaction'))
from contrast import ARMS,load_set,plan,Library,key
from domain_stats import analyze

def catalogue(a):
    lib=Library(names=[])
    pts=[(t,e,r) for t,e,r,f in plan() if f=='HF']
    assert len(pts)==86
    labels=[(t,e*10,r*10) for t,e,r in pts]
    selected=[];info={};ix={arm:{} for arm in ARMS}
    for i,pt in enumerate(pts):
        if a.check and not all((a.grid/key(*pt,arm)/'cpu_check.json').exists() for arm in ('HF','HF2')):continue
        origin=len(lib)
        meta,items=load_set(lib,a.thermal,a.grid,pt)
        info[i]=meta
        if not all(q['eligible'] for q in meta.values()):continue
        selected.append(i)
        for j,arm in enumerate(ARMS):
            assert lib.items[origin+j] is items[arm]
            ix[arm][i]=origin+j
    assert np.array_equal(combinations.STEP,[2,20,10])
    selected=np.array(selected)
    C=combinations.corners(np.array(labels)[selected])
    C={int(selected[i]):selected[v] for i,v in C.items()}
    assert len(C)>0
    data={}
    for arm in ARMS:
        mat={i:lib.cascade(j) for i,j in ix[arm].items()}
        uni={i:TheoryCascade(q.w,UNIFORM,*interpolate(q,UNIFORM),q.meta) for i,q in mat.items()}
        data[arm]=(mat,uni)
    design=dict(labels=labels,arms=ARMS,seed=912448,reps=6,source=list(C),eligible=selected.tolist(),
               directions=[len(v) for v in C.values()],screen=info,lock=sha(a.lock),plan=sha(Path(__file__).with_name('FIELDS.md')))
    return design,C,data

def predict(X,Y,nets,dev):
    all_scores=[]
    with torch.inference_mode():
        for arm,group in nets.items():
            Z=images(X,Y,arm,dev)
            for net in group:all_scores.append(apply(net,Z).astype(float))
            del Z
    M=np.mean(all_scores,axis=0)
    assert M.shape==(len(X)*8,8) and np.isfinite(M).all()
    scores=[]
    for k in range(3):
        q=BITS[:,k].astype(bool)
        scores.append(logsumexp(M[:,q],axis=1)-logsumexp(M[:,~q],axis=1))
    return np.stack(scores,axis=1).reshape(len(X),8,3)

def main(a):
    if not a.check:
        assert len(json.loads((a.grid/'verification.json').read_text()))==174
        assert len(json.loads((a.thermal/'verification.json').read_text()))==172
    design,C,data=catalogue(a)
    label=np.array(design['labels'])
    print('materials',len(design['eligible']),'sources',len(C),'directions',sum(map(len,C.values())),flush=True)
    if a.check:
        # Membership, rendering and matched randomization only. No scored maps.
        for i in list(C)[:3]:
            rows=[next(generate(design['seed'],0,i,C[i],data[arm],False)) for arm in ARMS]
            assert all(np.array_equal(r['seeds'],rows[0]['seeds']) for r in rows)
            assert all(np.isfinite(r['target']).all() for r in rows)
        print('Pilot passed, no model inference.')
        return
    a.out.mkdir(exist_ok=True,parents=True)
    dump(a.out/'design.json',design)
    dev=setup(a.device)
    nets=models(dev,a.models,json.loads(a.lock.read_text()))
    blocks=[]
    for rep in range(design['reps']):
        compare=[];extra=[];ref=None
        for arm in ARMS:
            items=[r for i,options in C.items() for r in generate(design['seed'],rep,i,options,data[arm],False)]
            w={k:np.stack([r[k] for r in items]) for k in items[0]}
            keys=('origin','material','drift','render','seeds','rep')
            if ref is None:ref={k:w[k] for k in keys}
            assert all(np.array_equal(ref[k],w[k]) for k in keys)
            assert np.all(abs(label[w['material']]-label[w['origin']][:,None,:])==BITS*combinations.STEP)
            extra.append((w['extent0'][:,None,0]+w['extent'][:,:,0]).astype(int))
            compare.append(predict(w['survey'],w['target'],nets,dev))
            print('rep',rep,arm,len(items)*8,flush=True)
            del items,w
        del ref['seeds']
        blocks.append(dict(**ref,extra=np.stack(extra,axis=1),score=np.stack(compare,axis=1)))
    results={k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    np.savez_compressed(a.out/'scores.npz',**results)
    analyze(a.out,a.lock,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--grid',type=Path,required=True)
    p.add_argument('--thermal',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--device',default='2')
    main(p.parse_args())
