"""Substitute exactly one third of the matched training blocks."""
from rescue_train import (np,Path,argparse,training,schedule,sha,dump,json,time,plan,load_set,
                            Library,TheoryCascade,UNIFORM,interpolate,generate,corners)

def run(a):
    t0=time.monotonic()
    root=a.old/'mixed'/'train'
    old=json.loads((root/'design.json').read_text())
    hashes=json.loads((root/'complete.json').read_text())
    assert len(hashes)==48 and old['seed']==912620
    base=np.array(old['labels'])
    pts=[(t,e,r)for t,e,r,f in plan()if f=='HF']
    assert np.array_equal(base,[(t,e*10,r*10)for t,e,r in pts])
    lib=Library(names=[])
    pool={mode:{}for mode in ('LMF','HF2','HF')}
    for i,pt in enumerate(pts):
        meta,items=load_set(lib,a.thermal,a.fields,pt)
        if all(v['eligible']for v in meta.values()):
            for mode in pool:pool[mode][i]=lib.cascade(lib.names.index(items[mode]['name']))
    ix=np.array(sorted(pool['HF']))
    C={int(ix[j]):ix[seq]for j,seq in corners(base[ix]).items()}
    assert len(ix)==85 and len(C)==67
    seq=schedule(C)
    assert old['order']==[list(v)for v in seq]
    data={}
    for arm,q in pool.items():
        data[arm]=(q,{i:TheoryCascade(m.w,UNIFORM,*interpolate(m,UNIFORM),m.meta)for i,m in q.items()})
    cells=np.array([8*m+v for i,rep,m,v in seq])
    rng=np.random.default_rng(912780)
    use=cells//8
    test=[]
    for k in range(16):
        choice=np.flatnonzero(cells==k)
        assert len(choice)==180
        test.append(int(choice[0]))
        use[rng.choice(choice,60,replace=False)]=2
    assert np.array_equal(np.bincount(use),[960]*3)
    out=a.out/'train';out.mkdir(parents=True,exist_ok=True)
    spec=dict(seed=912780,old=sha(root/'complete.json'),plan=sha(Path(__file__).with_name('TRIAD.md')),
              order=use.tolist(),arms=list(pool),rechecked=test)
    if (out/'design.json').exists():assert json.loads((out/'design.json').read_text())==spec
    else:dump(out/'design.json',spec)
    done={}
    for k,(name,digest) in enumerate(sorted(hashes.items())):
        dest=out/name
        if not dest.exists():
            assert sha(root/name)==digest
            with np.load(root/name,allow_pickle=False)as f:batch=dict(f.items())
            for j in range(60):
                idx=k*60+j;i,rep,m,v=seq[idx]
                def render(model):
                    return next(generate(912620,rep,i,C[i],data[model],True))
                if idx in test:
                    z=render(list(pool)[m])
                    assert all(np.array_equal(z[tag],batch[tag][j])for tag in ('survey','target'))
                if use[idx]!=2:continue
                q=render('HF')
                assert q['render']*4+q['drift']==v
                for tag in ('survey','target'):batch[tag][j]=q[tag]
            assert all(np.isfinite(v).all() for v in batch.values())
            tmp=dest.with_suffix('.partial.npz')
            np.savez(tmp,**batch)
            tmp.replace(dest)
        done[name]=sha(dest)
        print(k+1,len(hashes),round(time.monotonic()-t0,1),flush=True)
    dump(out/'complete.json',done)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('fields','thermal','old','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
