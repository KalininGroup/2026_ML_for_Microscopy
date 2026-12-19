"""Frozen test of registration and interpolation between unseen angle midpoints."""
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import json,argparse,sys
from heldout import SEEDS,FIELDS,LIBRARIES,COLUMNS
from generate_profiles import write
from statistics_pairs import auc,summarize_groups

FEATURES=list(COLUMNS[:4])+[k+'_'+v for k in LIBRARIES for v in ['free','shared','source_loss','target_loss']]
METHODS=list(COLUMNS[:4])+['align','unaligned']+[k+'_'+v for k in LIBRARIES for v in ['free','shared','locked']]
BOOT_SEED=7421649

def interval(values,level=.975):
    v=np.asarray(values,float);assert v.ndim==1 and np.isfinite(v).all() and len(v)>0
    rng=np.random.default_rng(BOOT_SEED)
    q=(1.-level)*.5
    draws=rng.choice(v,size=(20000,len(v))).mean(1)
    return dict(n=len(v),values=v.tolist(),mean=float(v.mean()),level=level,interval=np.quantile(draws,[q,1-q]).tolist(),
                positive=int(np.sum(v>0)),negative=int(np.sum(v<0)),ties=int(np.sum(v==0)))

def endpoint(v,t):
    result=interval(v)
    result.update(target=t,passes=bool(result['mean']>=t and result['interval'][0]>0))
    return result

def load(base,stage,mode,field):
    plan=json.loads((base/(stage+'_plan.json')).read_text())
    assert plan['stage']==stage and plan['seed']==SEEDS[stage] and plan['reps']==12
    data=[];meta=[];all_edges=[];sig=[]
    for f in sorted(base.glob(stage+'_'+mode+'_*/done.json')):
        r=json.loads(f.read_text());conf=r['config']
        assert conf['seed']==plan['seed'] and conf['reps']==plan['reps'] and conf['mode']==mode
        all_edges+=conf['edges'];sig.append((r['survey_sha256'],r['pool_sha256']))
        rec=json.loads((f.parent/'label.json').read_text())
        assert len(rec)==len(conf['edges'])*12*8
        meta+=rec
        with np.load(f.parent/(field+'.npz'),allow_pickle=False) as d:data.append(dict(d))
    assert all_edges==plan['edges'] and len(meta)==len(all_edges)*12*8
    Z={k:np.concatenate([d[k] for d in data],axis=0) for k in data[0]}
    assert all(len(v)==len(meta) and np.isfinite(v).all() for v in Z.values())
    def vec(name):return np.array([r[name] for r in meta])
    y=vec('y')
    np.testing.assert_array_equal(y.reshape(-1,2),np.tile([0,1],(len(meta)//2,1)))
    fam,g=np.unique(np.c_[vec('eps'),vec('r')],axis=0,return_inverse=True)
    truth0=np.c_[vec('t')/100.,vec('eps'),vec('r')/10.]
    truth1=truth0.copy()
    truth1[:,0]=np.where(y==0,vec('t'),vec('u'))/100.
    assert np.allclose(np.abs(truth0[:,0]-truth1[:,0]),y*.02)
    return dict(Z=Z,truth0=truth0,truth1=truth1,y=y,group=g.reshape(-1),families=fam.tolist(),
                drift=vec('drift'),strict=vec('strict'),extent=vec('n_out')+vec('survey_out'),
                first=np.array([i%8==0 for i in range(len(y))]),n_edges=len(all_edges),sig=sig)

def features(d):return np.column_stack([d['Z'][k] for k in FEATURES])

def scores(d,clf):
    return {**{k:d['Z'][k] for k in METHODS},'fusion':clf.decision_function(features(d))}

def fit(dev):
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000))
    clf.fit(features(dev),dev['y'])
    cutoffs={k:float(np.quantile(z[dev['y']==0],.95,method='higher')) for k,z in scores(dev,clf).items()}
    transform,model=clf.steps[0][1],clf.steps[1][1]
    coef=dict(inputs=FEATURES,mean=transform.mean_.tolist(),scale=transform.scale_.tolist(),
              coefficient=model.coef_.ravel().tolist(),intercept=float(model.intercept_.item()))
    return dict(cutoffs=cutoffs,coefficients=coef),clf

def measurement(d):
    tab={}
    for name in LIBRARIES:
        tab[name]={}
        for role,truth,flag in [('source',d['truth0'],d['first']),('target',d['truth1'],np.ones(len(d['y']),bool))]:
            pred=d['Z'][name+'_'+role]
            er=np.abs(pred[flag]-truth[flag])
            if name=='original':assert np.min(er[:,0])>=.01-1.e-8
            match=np.isclose(er,0.,atol=1.e-8)
            tab[name][role]=dict(n=len(er),exact=float(np.mean(match.all(1))),mae=er.mean(0).tolist(),
                                exact_each=match.mean(0).tolist(),within_half_step=float((er[:,0]<.01000001).mean()))
    return tab

def evaluate(d,clf,cuts,flag):
    y=d['y'][flag];g=d['group'][flag]
    if not len(y):return None
    ids=sorted(set(g))
    table={}
    groups={}
    for name,val in scores(d,clf).items():
        z=val[flag]
        mac=summarize_groups(y,z,g)
        q=cuts[name]
        r=dict(auc=auc(y,z),macro_auc=float(mac.mean()),by_family=mac.tolist(),threshold=q,
               fpr=float((z[y==0]>q).mean()),tpr=float((z[y==1]>q).mean()))
        if name.endswith(('_free','_shared','_locked')):
            r.update(fpr_zero=float((z[y==0]>0).mean()),tpr_zero=float((z[y==1]>0).mean()))
        table[name]=r;groups[name]=mac
    return dict(n=len(y),n0=int((y==0).sum()),n1=int((y==1).sum()),families=[d['families'][i] for i in ids],
                methods=table,matched_vs_original=endpoint(groups['matched']-groups['original_free'],.05),
                fusion_vs_original=interval(groups['fusion']-groups['original_free'],.95),
                matched_vs_align=interval(groups['matched']-groups['align'],.95))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=list(SEEDS),required=True)
    parser.add_argument('--error',type=Path)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    primary={'stage':a.stage}
    seen={}
    for field in FIELDS:
        dev=load(a.root,'dev','native',field)
        frozen,clf=fit(dev)
        frozenfile=a.out/('frozen_'+field+'.json')
        if a.stage=='dev':write(frozenfile,frozen)
        else:
            assert frozenfile.exists() and json.loads(frozenfile.read_text())==frozen
        for mode in ('native','common'):
            d=load(a.root,a.stage,mode,field)
            if a.stage=='confirm':
                assert not set(map(tuple,dev['families'])).intersection(map(tuple,d['families']))
            if mode in seen:assert d['sig']==seen[mode]
            else:seen[mode]=d['sig']
            def report(flag):return evaluate(d,clf,frozen['cutoffs'],flag)
            allrows=report(np.ones(len(d['y']),bool))
            result=dict(stage=a.stage,field=field,mode=mode,n_directed_transitions=d['n_edges'],
                        outside=int((d['extent']>0).sum()),all=allrows,strict=report(d['strict']),
                        drift={k:report(d['drift']==k) for k in sorted(set(d['drift']))},parameter_errors=measurement(d))
            write(a.out/(a.stage+'_'+field+'_'+mode+'.json'),result)
            print(a.stage,field,mode,allrows['n'],{k:round(v['macro_auc'],5) for k,v in allrows['methods'].items() if k in ('matched','align','original_free','mean_free','displacement_free','fusion')},flush=True)
            if field=='bias33' and mode=='native':primary['detection']=allrows['matched_vs_original']
    if a.error:
        obj=json.loads(a.error.read_text())['groups']
        for k in (a.stage,a.stage+'_strict'):
            if not obj.get(k):continue
            u=obj[k]['projected']
            primary[k+'_displacement']=endpoint(np.array(u['mean']['groups'])-np.array(u['displacement']['groups']),.002)
    write(a.out/(a.stage+'_endpoints.json'),primary)

if __name__=='__main__':main()
