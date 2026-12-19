"""Evaluate the frozen operating points on paired clean and noisy acquisitions."""
from noise_cut import np,Path,argparse,json,sha,fit,blend
from unseen_stats import calculate,BITS

def bounds(x,pick):
    a,b=np.quantile(x[pick].mean(1),[.025,.975],axis=0)
    return dict(mean=x.mean(0).tolist(),low=a.tolist(),high=b.tolist())

def evaluate(root,verify):
    lock=json.loads((root/'locked.json').read_text())
    cuts=fit(root.parent/'binary')
    assert all(v==lock[k]for k,v in cuts.items())
    records={}
    for tag in ('normal','high'):
        f=root/tag
        d=json.loads((f/'design.json').read_text())
        assert d['plan']==lock['plan'] and d['noise']==tag and d['seed']==912820
        assert d['calibrated']==sha(root/'locked.json') and d['lock']==lock['source']
        assert d['arms']==['LMF','HF2','HF'] and d['classifiers']==['frozen','mixed','only','triad']
        with np.load(f/'scores.npz',allow_pickle=False)as v:records[tag]=dict(v.items())
        if tag=='normal':base=d
        else:assert base==dict(d,noise='normal')
    for k in records['normal']:
        if k=='score':
            assert not np.array_equal(records['normal'][k],records['high'][k])
        else:assert np.array_equal(records['normal'][k],records['high'][k]),k
    v=records['normal']
    src=v['origin'];rep=v['rep'];m=v['material'];h=v['drift'];r=v['render']
    n=len(src)
    assert n==6*8*44 and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*6+rep)*4+h)*2+r).size==n
    x=np.array(d['labels'])
    assert np.array_equal(x[src],x[m[:,0]])
    assert np.all(abs(x[m]-x[src][:,None,:])==BITS*[2,20,10])
    assert np.all(h.reshape(-1,8)==np.tile(np.arange(4),2)) and np.all(r.reshape(-1,8)==np.repeat([0,1],4))
    family=x[src,1]*100+x[src,2]
    answer=dict(seed=912821,draws=20000,pairs_per_level=n*3*8,hf2=lock['hf2'],rest=lock['rest'])
    for tag,data in records.items():
        out=answer[tag]={}
        score=data['score'];z=data['logit']
        assert score.shape==(n,3,4,8)and z.shape==(n,3,4,3)and np.isfinite(score).all()and np.isfinite(z).all()
        p,main=blend(score,z)
        cut=np.where(p>=.5,lock['hf2'],lock['rest'])
        for q,view in enumerate(['native','uniform']):
            use=(r==q)
            g=family[use];keys=np.unique(g)
            assert len(keys)==12
            pick=np.random.default_rng(912821).integers(len(keys),size=(20000,len(keys)))
            summary=out[view]=dict(families=keys.tolist(),pairs=int(use.sum()*8),fields={})
            bank=[];ref=[]
            for j,name in enumerate(d['arms']):
                y=main[use,j]
                reference=calculate(score[use,j].mean(1)[:,:,None],g,0)
                chosen=calculate(y[...,None],g,0)
                bank.append(chosen['by_family']);ref.append(reference['by_family'])
                res=summary['fields'][name]=dict(auc=chosen['auc'],pooled=reference['auc'])
                for rule,threshold in [('selected',cut[use,j,None]),('global',max(lock['hf2'],lock['rest'])),('zero',0.)]:
                    alarm=(y>threshold).reshape(-1,4,2)
                    assert alarm.shape==(len(g),4,2)
                    u=np.array([alarm[g==key].mean(0) for key in keys])
                    rates=bounds(u,pick)
                    point=u.mean(0)
                    rates['pass']=bool((point[:,0]<=.05).all() and (point[:,1]>=.50).all())
                    res[rule]=rates
            for key in ('selected','global','zero'):
                tables=np.array([f[key]['mean'] for f in summary['fields'].values()])
                summary[key]=dict(passed=int(((tables[:,:,0]<=.05)&(tables[:,:,1]>=.5)).sum()),
                    max_fpr=float(tables[:,:,0].max()),min_tpr=float(tables[:,:,1].min()))
            a,b=np.array(bank),np.array(ref)
            lower,upper=np.quantile(a[:,pick].mean(2).min(0)-b[:,pick].mean(2).min(0),[.025,.975])
            summary['minimum']=dict(chosen=float(a.mean(1).min()),pooled=float(b.mean(1).min()),low=float(lower),high=float(upper))
            print(tag,view,summary['selected'],summary['minimum'])
    answer['success']=answer['normal']['native']['selected']['passed']==12
    answer['survives']=answer['high']['native']['selected']['passed']==12
    file=root/'summary.json'
    if verify:assert json.loads(file.read_text())==answer
    else:file.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    evaluate(a.folder,a.verify)
