"""Secondary ROC and fixed-cutoff operating points. See extension/OPERATING_POINTS.md."""
from pathlib import Path
import numpy as np
import argparse, json
from sklearn.metrics import roc_curve, roc_auc_score
from generate_profiles import write
from analyze_factorial import aggregate,train_dir,REPS,Library


def curve(y,z):
    x,t,_=roc_curve(y,z,drop_intermediate=False)
    assert x[0]==t[0]==0 and x[-1]==t[-1]==1
    def at(v):
        return float(np.interp(v,x,t))
    m=x<=.05
    partial=float(np.trapezoid(np.r_[t[m],at(.05)],np.r_[x[m],.05])/.05)
    # Independent check against the standardized partial AUC, on the same tied data.
    standard=roc_auc_score(y,z,max_fpr=.05)
    direct=(2.*standard-1.)*(1.-.025)+.025
    assert abs(direct-partial)<1.e-10
    return np.array([partial,at(.01),at(.05)])


def interval(d):
    u=np.asarray(d,float)
    rng=np.random.default_rng(7421649)
    b=rng.choice(u,(20000,len(u))).mean(1)
    return dict(mean=float(u.mean()),interval=np.quantile(b,[.025,.975]).tolist(),values=u.tolist())


def on_grid(a,field,arm):
    n=2 if arm=='dev' else REPS[arm]
    base=train_dir(a.root,field) if arm=='dev' else a.root/'confirm'/arm/field
    data=aggregate(a.labels,base,n)
    rows=[]
    for i in range(n):
        path=a.split/('%s_%03d_%s.npz'%(arm,i,field))
        with np.load(path,allow_pickle=False) as rec:
            rows.append(rec['features'])
    return data,np.log(np.maximum(1.e-7,np.concatenate(rows)))


def middle(a,field,stage,mode):
    from heldout_stats import load
    d=load(a.root,stage,mode,field)
    rows=[]
    for item in sorted(a.root.glob(stage+'_'+mode+'_*/done.json')):
        cfg=json.loads(item.read_text())
        path=a.split/(item.parent.name+'_'+field+'.npz')
        hashes=json.loads(path.with_suffix('.json').read_text())['hashes']
        assert cfg['config']==hashes['config'] and cfg['survey_sha256']==hashes['src']
        assert cfg['fields'][field]['target_sha256']==hashes['dst']
        with np.load(path,allow_pickle=False) as r:
            rows.append(r['X'])
    X=np.concatenate(rows)
    np.testing.assert_array_equal(X[:,0],d['Z']['matched'])
    return d,np.log(np.maximum(1.e-7,X))


def cutoffs(a,field):
    old=a.kind=='grid'
    stem='fitted_' if old else 'frozen_split_'
    cfg=json.loads((a.split/(stem+field+'.json')).read_text())
    d,F=on_grid(a,field,'dev') if old else middle(a,field,'dev','native')
    y,g=d['y'],d['group']
    result={}
    for name in ('raw','ratio','slope','roughness'):
        result[name]=[]
        for i,rule in enumerate(cfg[name] if old else [cfg[name]]):
            mask=(y==0)&(g!=i) if old else (y==0)
            score=F[mask,0]-F[mask,1:]@np.array(rule['weights'])
            assert len(score)==rule['n_null']
            q1,q5=np.quantile(score,[.99,.95],method='higher')
            np.testing.assert_allclose(q5,rule['high'],atol=2.e-14,rtol=0.)
            result[name].append(dict(weights=rule['weights'],high1=float(q1),high5=rule['high']))
    return result


def compare(rules,d,F,mask):
    if not mask.any():
        return None
    y,g=d['y'][mask],d['group'][mask]
    V=F[mask]
    selector=g if len(rules['raw'])>1 else np.zeros(len(y),dtype=int)
    ids=np.unique(g)
    rec={}
    per={}
    assert len(y)==len(V)
    for name,entries in rules.items():
        w=np.array([v['weights'] for v in entries])
        z=V[:,0]-(np.sum(V[:,1:]*w[selector],axis=1) if len(entries)>1 else V[:,1:]@w[0])
        one=np.array([curve(y[g==k],z[g==k]) for k in ids])
        fields=['area_to_5','sensitivity_at_1','sensitivity_at_5']
        fixed={}
        for i in (1,5):
            high=np.array([v['high%d'%i] for v in entries])
            pred=z>high[selector]
            fixed[str(i)]=dict(fpr=float(pred[y==0].mean()),tpr=float(pred[y==1].mean()),
                               false=int(pred[y==0].sum()),true=int(pred[y==1].sum()))
            extra=[[pred[(g==k)&(y==j)].mean() for j in (0,1)] for k in ids]
            one=np.column_stack([one,np.array(extra)])
            fields+=['actual_fpr_%d'%i,'actual_tpr_%d'%i]
        per[name]=one
        rec[name]=dict(macro={k:float(v) for k,v in zip(fields,one.mean(0))},fixed=fixed,
                     minus_raw={field:interval(series) for field,series in zip(fields,(one-per['raw']).T)})
    return dict(families=ids.tolist(),n0=int((y==0).sum()),n1=int((y==1).sum()),methods=rec)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',choices=['grid','middle'],required=True)
    parser.add_argument('--stage',choices=['dev','confirm'],required=True)
    for k in ('root','split','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    old=a.kind=='grid'
    if old:
        a.labels=Library().labels()
    for field in ('bias33','zoom'):
        rules=cutoffs(a,field)
        lock=a.out/('cuts_'+field+'.json')
        if a.stage=='dev' or old:
            write(lock,rules)
        else:
            assert json.loads(lock.read_text())==rules
        for arm in (REPS if old else ('native','common')):
            d,F=on_grid(a,field,arm) if old else middle(a,field,a.stage,arm)
            result=compare(rules,d,F,np.ones(len(d['y']),bool))
            if old:
                original=json.loads((a.split/('summary_'+arm+'_'+field+'.json')).read_text())
            else:
                original=json.loads((a.split/('summary_'+a.stage+'_'+field+'_'+arm+'.json')).read_text())['all']['methods']
            for name,m in result['methods'].items():
                assert (m['fixed']['5']['false'],m['fixed']['5']['true'])==(original[name]['false'],original[name]['true'])
            strict=None if old else compare(rules,d,F,d['strict'])
            write(a.out/(a.stage+'_'+field+'_'+arm+'.json'),dict(all=result,strict=strict))
            print(field,arm,'avg to 5%, TPR at 1%, at 5%',[(k,*np.round(list(m['macro'].values())[:3],5).tolist()) for k,m in result['methods'].items()],flush=True)


if __name__=='__main__':
    main()
