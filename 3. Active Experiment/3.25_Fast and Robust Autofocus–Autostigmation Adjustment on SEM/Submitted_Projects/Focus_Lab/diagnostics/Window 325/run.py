"""One model per training split. No fit or action uses a simulated image."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import *
import tune
from learn import samples
from sklearn.ensemble import ExtraTreesRegressor
OUT=home/'results'
def arms(kind):
    pairs=['search','learn','swap','probe']
    names=pairs+['coarse','coarseH','axes','axesH','safe','safeH']
    if kind=='translated':names+=['safe2','safe2H','safeProbe','safeSwap']
    names+=['blind','shortlist','tuned','safeTuned','pos4','neg4']
    return names
def run_arm(ep,name,donor,config=None):
    if name in ('blind','shortlist'):return call(ep,prior,name=='shortlist')
    if name in ('tuned','safeTuned'):return call(ep,fast if name=='tuned' else bounded,'search',config[1])
    if name in ('pos4','neg4'):return call(ep,fast,'learn',(1,))
    fn=bounded if name.startswith('safe')else fast
    mode={'swap':'swap','safeSwap':'swap','probe':'probe','safeProbe':'probe'}.get(name,'learn' if name.endswith('H') or name=='learn' else 'search')
    steps=(2,1) if name in ('coarse','coarseH','safe2','safe2H')else (1,)
    return call(ep,fn,mode,steps,(Z,Z)if mode=='probe'else donor)
def seed(v,kind,index,side):
    return 32516000+int(v[-2:])*1000+100*int(kind=='wall')+index*2+side
def episodes(v,kind,score,jumps,all_scores,stress):
    configs=tune.chosen(date[v],kind)
    names=arms(kind)
    blocks=list(layouts(half(v),kind))
    total=sum(len(qq)for _,qq,_,_ in blocks)
    data=np.full((2,len(names),total,len(FIELDS)),-99,np.int16)
    locs=[]
    for i,(c,qs,ref,shift) in enumerate(blocks):
        offset=len(locs)
        prefix={}
        locs.extend([(*c,*q)for q in qs])
        for side,limits in enumerate((ref,shift)):
            draws=plans(qs,limits,jumps,seed(v,kind,i,side))
            for j,q in enumerate(qs):
                for a,name in enumerate(names):
                    if name in ('blind','shortlist')and side==0:continue
                    strict=name in ('search','learn','coarse','coarseH','axes','axesH','probe','tuned','pos4','neg4')
                    conf=configs['strict' if name=='tuned'else 'known']if name in ('tuned','safeTuned')else None
                    ep=Recorded(q,limits,all_scores[conf[0]] if conf else score,stress.get(name,jumps),
                        rule='axes'if name.startswith('axes')else 'camera',trace=strict)
                    row=run_arm(ep,name,draws[q],conf)
                    if strict:
                        if not side:prefix[j,name]=ep.path
                        else:
                            base=prefix[j,name]
                            length=min(len(base),len(ep.path))
                            assert ep.path[:length]==base[:length]
                            if len(ep.path)<len(base):assert row[-1]==2
                            if len(ep.path)>len(base):assert data[0,a,offset+j,-1]==2
                    if name.startswith('safe') or name in ('blind','shortlist'):assert row[-1] in (0,1,4)
                    assert row[-1]!=3
                    data[side,a,offset+j]=row
    p=OUT/(v+'-'+kind+'.npz')
    assert not p.exists()
    with p.open('xb')as f:
        np.savez_compressed(f,locations=np.array(locs,np.int8),results=data,arms=names,reasons=REASONS,fields=FIELDS)
    return dict(v=v,kind=kind,starts=total,episodes=total*(len(names)*2-2),sha=sha(p))
def weighted(tr,sign):
    sets=[samples(v)for v in tr]
    x,y=[np.concatenate(t)for t in zip(*sets)]
    weights=[]
    for a,b in sets:
        w=np.where(b[:,0]*sign>0,4.,1.)
        weights.append(w/w.sum())
    reg=ExtraTreesRegressor(n_estimators=64,random_state=325,max_features=.65,min_samples_leaf=6,n_jobs=1)
    return reg.fit(x,y,sample_weight=np.concatenate(weights))
def fold(d):
    tr,te=partitions()['day'+d]
    assert set(te)=={v for v in vols if date[v]==d} and set(tr)==set(vols)-set(te)
    model=train(tr);model.n_jobs=1
    stress={'pos4':weighted(tr,1),'neg4':weighted(tr,-1)}
    checked=[]
    for v in te:
        f=read(v)
        score,jumps=build(f,model)
        sc=tune.scores(v)
        assert sc['multi']==score
        alts={n:build(f,m)[1]for n,m in stress.items()}
        for k in ('translated','wall'):
            checked.append(episodes(v,k,score,jumps,sc,alts))
        print(now(),v,'complete',flush=True)
    return dict(test_date=d,training=tr,test=te,checks=checked)
if __name__=='__main__':
    from seal_window import check
    token=check()
    print(now(),'start',token,flush=True)
    tune.prepare()
    with ProcessPoolExecutor(max_workers=5)as pool:
        results=list(pool.map(fold,days))
    total=sum(row['episodes']for s in results for row in s['checks'])
    write(OUT/'runs.json',dict(lock=token,finished=now(),folds=results,total=total,
                              tune={n:sha(OUT/n)for n in ('candidates.csv','selected.csv')}))
    print(now(),total,flush=True)
