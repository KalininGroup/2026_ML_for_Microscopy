"""Matched training data for the two continuation conditions."""
from rescue_train import (np,Path,argparse,schedule,sha,dump,json,time,Library,
                          TheoryCascade,UNIFORM,interpolate,generate,ROOT)
import combinations,sys
from materials import eligibility
from path_effect_stats import measure
sys.path.insert(0,str(ROOT/'pathways'))
from comparison import bundle,common,keys

def materials(a):
    rows=keys()
    expected=json.loads((a.source/'materials.json').read_text())['status']
    arms=['UA','U0','DA']
    lib=Library(wcrop=110,names=[])
    data={s:{} for s in arms}
    xyz=np.array(rows)*[1,10,10]
    for i,point in enumerate(rows):
        record=expected[i]
        assert list(point)==record['point']
        if not record['eligible']:continue
        samples,_=bundle(a,point,arms)
        use=common(samples,40)
        assert use==record['matched']
        for field,traj in zip(arms,samples):
            k=lib.add('%s_%d'%(field,i),np.array(use)/10.,traj[0]['w'],
                      np.stack([traj[j]['Af'] for j in use]),np.stack([traj[j]['Ac'] for j in use]),
                      kind='direction',theta=point[0]/100.,eps=point[1],w0w1=point[2]/10.)
            assert eligibility(lib.items[k])['eligible']
            data[field][i]=lib.cascade(k)
    active=np.array(sorted(data['UA']))
    C={int(active[i]):active[t] for i,t in combinations.corners(xyz[active]).items()}
    assert (len(active),len(C),sum(len(s)for s in C.values()))==(78,56,136)
    paired={}
    for arm,q in data.items():
        paired[arm]=(q,{i:TheoryCascade(m.w,UNIFORM,*interpolate(m,UNIFORM),m.meta) for i,m in q.items()})
    return dict(seed=912730,reps=6,labels=xyz.tolist(),source=list(C),eligible=active.tolist(),arms=arms,
                directions=[len(q)for q in C.values()],lock=sha(a.lock),cuts=sha(a.cuts),
                thresholds=json.loads(a.cuts.read_text())['cuts'],plan=sha(Path(__file__).with_name('PATH_EFFECT.md'))),C,paired

def split(a):
    d,C,data=materials(a)
    label=np.array(d['labels'])
    train={};test={}
    for i,options in C.items():
        seen=np.isin(label[options,0],[100,102,108,110])
        for table,ok in ((train,seen),(test,~seen)):
            good=options[ok.all(axis=1)]
            if len(good):table[i]=good
    tx=np.unique(np.vstack(list(train.values())))
    vx=np.unique(np.vstack(list(test.values())))
    assert not np.intersect1d(tx,vx).size
    assert set(label[tx,0])=={100,102,108,110} and set(label[vx,0])=={104,106}
    meta=dict(labels=d['labels'],plan=sha(Path(__file__).with_name('MIXPATH.md')),
              train={str(i):t.tolist()for i,t in train.items()},test={str(i):t.tolist()for i,t in test.items()},
              train_vertices=tx.tolist(),test_vertices=vx.tolist(),parent=d['plan'])
    print('split',len(train),len(test),'vertices',len(tx),len(vx),flush=True)
    return meta,train,test,data

def run(a):
    t0=time.monotonic()
    out=[a.out/k/'train'for k in ('reference','adapted')]
    for d in out:d.mkdir(exist_ok=True,parents=True)
    if a.finalize:
        for d in out:
            assert (d/'design0.json').read_bytes()==(d/'design1.json').read_bytes()
            (d/'design.json').write_bytes((d/'design0.json').read_bytes())
            files=sorted(d.glob('rep*.npz'));assert len(files)==48
            dump(d/'complete.json',{f.name:sha(f)for f in files})
        return
    meta,train,test,data=split(a)
    seq=schedule(train,seed=912810)
    meta.update(order=seq,seed=912810)
    for d in out:dump(d/f'design{a.part}.json',meta)
    for k in range(a.part,48,2):
        paths=[d/f'rep{k:03}.npz' for d in out]
        if all(f.is_file()for f in paths):continue
        samples=[[],[]]
        for i,rep,m,z in seq[60*k:60*(k+1)]:
            def render(arm):
                return next(generate(912810,rep,i,train[i],data[arm],True))
            base=render('UA');x=render('U0');y=render('DA') if m else x
            for key in ('material','seeds','drift','render','origin'):
                assert np.array_equal(x[key],y[key])and np.array_equal(x[key],base[key])
            assert x['render']*4+x['drift']==z
            for s,row in zip(samples,(x,y)):s.append(dict(survey=base['survey'],target=row['target']))
        for file,lst in zip(paths,samples):
            batch={key:np.stack([b[key]for b in lst])for key in ('survey','target')}
            assert all(np.isfinite(v).all()for v in batch.values())
            tmp=file.with_suffix('.partial.npz')
            np.savez(tmp,**batch)
            tmp.replace(file)
        print(k,round(time.monotonic()-t0,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('thermal','grid','source','cuts','lock','out'):p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--part',type=int,choices=[0,1],default=0)
    p.add_argument('--finalize',action='store_true')
    run(p.parse_args())
