"""Secondary, pre-specified transfer test of an internal split reference. See INTERLACED_SPLIT.md."""
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
import argparse,json
from heldout import catalogue,render,cut,FIELDS,SEEDS,PICKS,OPTIONS,run,write,array_hash
from heldout_stats import interval,load,auc,summarize_groups
from split_calibration import make_pair,roughness

def block(a,truth,tag,field,conf,S,Y):
    rec=conf['fields'][field]
    T=cut(Y,field)
    assert rec['target_sha256']==array_hash(T)
    path=a.out/(tag+'_'+field+'.npz')
    manifest=path.with_suffix('.json')
    with np.load(a.root/tag/(field+'.npz'),allow_pickle=False) as f:d=f['matched']
    meta=dict(src=conf['survey_sha256'],dst=rec['target_sha256'],matched=array_hash(d),field=field,config=conf['config'])
    if path.exists() and manifest.exists():
        assert json.loads(manifest.read_text())['hashes']==meta
        with np.load(path,allow_pickle=False) as o:return o['X']
    u,v=make_pair(S,field)
    score,stat=run(u,v,np.arange(len(u)),field,devices=a.gpus,batch=a.batch,**OPTIONS[PICKS[field]])
    split=score['matched'].reshape(2,-1)
    X=np.column_stack([d,np.repeat(split.mean(0),8),roughness(T,2),np.repeat(roughness(S,1),8),roughness(T,1)])
    assert np.isfinite(X).all() and (X>=0).all()
    np.savez_compressed(path,X=X,split=split)
    write(manifest,dict(hashes=meta,run=stat))
    return X

def features(a,stage,mode,limit=None):
    truth,edges,_=catalogue(a.solutions,stage)
    out={field:[] for field in FIELDS}
    checked=[]
    for f in sorted(a.root.glob(stage+'_'+mode+'_*/done.json'))[:limit]:
        tag=f.parent.name
        info=json.loads(f.read_text());conf=info['config']
        assert conf['seed']==SEEDS[stage] and conf['reps']==12 and mode==conf['mode']
        checked+=conf['edges']
        if all((a.out/(tag+'_'+field+'.npz')).exists() and (a.out/(tag+'_'+field+'.json')).exists() for field in FIELDS):
            for field in FIELDS:
                path=a.out/(tag+'_'+field+'.npz')
                src=json.loads(path.with_suffix('.json').read_text())['hashes']
                assert src['config']==conf and src['src']==info['survey_sha256'] and src['dst']==info['fields'][field]['target_sha256']
                with np.load(path,allow_pickle=False) as z:out[field].append(z['X'])
            continue
        S,Y,meta=render(truth,conf['edges'],stage,mode,conf['reps'])
        assert array_hash(S)==info['survey_sha256'] and array_hash(Y)==info['pool_sha256']
        assert meta==json.loads((f.parent/'label.json').read_text())
        for field in FIELDS:out[field].append(block(a,truth,tag,field,info,S,Y))
        print(tag,'checked',len(S),len(Y),flush=True)
    if limit is None:assert checked==edges
    return {k:np.concatenate(v) for k,v in out.items()}

def train(d,Z):
    np.testing.assert_array_equal(Z[:,0],d['Z']['matched'])
    F=np.log(np.maximum(1.e-7,Z))
    mask=d['y']==0
    y=F[mask,0];x=F[mask,1:];u=x.mean(0);v=x.std(0)
    assert np.min(v)>0
    w=Ridge(alpha=1.).fit((x-u)/v,y).coef_/v
    slope=np.linalg.lstsq(x[:,:1]-u[0],y-y.mean(),rcond=None)[0][0]
    rules={}
    for name,c in [('raw',np.zeros(4)),('ratio',np.array([1.,0.,0.,0.])),
                   ('slope',np.array([slope,0.,0.,0.])),('roughness',w)]:
        high=float(np.quantile(y-x@c,.95,method='higher'))
        rules[name]=dict(weights=c.tolist(),high=high,n_null=len(y))
    return rules

def performance(d,Z,rules,mask):
    if not mask.sum():return None
    np.testing.assert_array_equal(Z[:,0],d['Z']['matched'])
    F=np.log(np.maximum(1e-7,Z[mask]))
    y=d['y'][mask];g=d['group'][mask]
    fam=np.unique(g)
    out=dict(families=[d['families'][i] for i in fam],n0=int(sum(y==0)),n1=int(sum(y==1)),methods={})
    for name,rule in rules.items():
        score=F[:,0]-F[:,1:]@np.array(rule['weights'])
        pred=score>rule['high']
        stats=dict(auc=summarize_groups(y,score,g),
                   fpr=np.array([pred[(g==k)&(y==0)].mean() for k in fam]),
                   tpr=np.array([pred[(g==k)&(y==1)].mean() for k in fam]))
        if name=='raw':base=stats
        out['methods'][name]=dict(macro_auc=float(stats['auc'].mean()),auc=auc(y,score),
                                   false=int(pred[y==0].sum()),true=int(pred[y==1].sum()),
                                   tpr=float(pred[y==1].mean()),fpr=float(pred[y==0].mean()),
                                   delta_vs_raw={k:interval(v-base[k],.95) for k,v in stats.items()},
                                   by_family={k:v.tolist() for k,v in stats.items()})
    return out

def main():
    parser=argparse.ArgumentParser()
    for k in ('solutions','root','out'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--stage',choices=['dev','confirm','pilot'],required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--batch',type=int,default=8)
    a=parser.parse_args()
    a.gpus=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='pilot':
        F=features(a,'dev','native',limit=1)
        for k,r in F.items():print(k,r.shape,float(r.min()),float(r.max()))
        return
    dev=features(a,'dev','native')
    rules={}
    for field in FIELDS:
        d=load(a.root,'dev','native',field)
        rules[field]=train(d,dev[field])
        f=a.out/('frozen_split_'+field+'.json')
        if a.stage=='dev':write(f,rules[field])
        else:assert f.exists() and json.loads(f.read_text())==rules[field]
    for mode in ('native','common'):
        Z=features(a,a.stage,mode)
        for field in FIELDS:
            d=load(a.root,a.stage,mode,field)
            def stats(mask):return performance(d,Z[field],rules[field],mask)
            result=dict(stage=a.stage,field=field,mode=mode,all=stats(np.ones(len(d['y']),bool)),strict=stats(d['strict']))
            write(a.out/('summary_'+a.stage+'_'+field+'_'+mode+'.json'),result)
            print(a.stage,field,mode,[(k,round(v['macro_auc'],4),round(v['fpr'],4),round(v['tpr'],4)) for k,v in result['all']['methods'].items()],flush=True)
if __name__=='__main__':main()
