"""Distinguish a change in measured material from a numerical continuation choice."""
from domains import (np,Path,argparse,generate,TheoryCascade,UNIFORM,interpolate,combinations,BITS,
    models,setup,sha,dump,json,Library,predict,sys,ROOT,torch)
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

def run(a):
    d,C,data=materials(a)
    label=np.array(d['labels'])
    print('Eligible',len(d['eligible']),'valid',len(C),flush=True)
    file=a.out/'design.json'
    if file.exists():assert d==json.loads(file.read_text())
    else:dump(file,d)
    frozen=json.loads(a.lock.read_text())
    assert frozen['previous']==json.loads(a.cuts.read_text())['weights']
    dev=setup(a.device)
    nets=[models(dev,a.models,{'weights':frozen['previous']}),models(dev,a.new/'mixed',frozen['mixed'])]
    packets=[]
    for rep in range(6):
        part=a.out/f'trial{rep}.npz'
        if not part.exists():
            ctx={};base=None;compare=[];extra=[]
            for field in d['arms']:
                rows=[r for i,options in C.items()for r in generate(d['seed'],rep,i,options,data[field],False)]
                w={k:np.stack([r[k]for r in rows])for k in rows[0]}
                if base is None:
                    assert field=='UA'
                    base=w['survey']
                    ctx={k:w[k]for k in ('origin','material','drift','render','seeds','rep','extent0','extent')}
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
        with np.load(part,allow_pickle=False)as f:packets.append(dict(f.items()))
    np.savez_compressed(a.out/'scores.npz',**{k:np.concatenate([d[k]for d in packets])for k in packets[0]})
    measure(a.out,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('grid','thermal','source','new','out','models','lock','cuts'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='0')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    run(a)
