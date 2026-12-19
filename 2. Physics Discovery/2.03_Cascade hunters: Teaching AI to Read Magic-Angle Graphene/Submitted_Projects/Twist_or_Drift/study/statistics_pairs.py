"""Cross-fitting and family-level paired inference for the change benchmark."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import json,sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from decision import release,LAMBDA_GRID,all_independent
from pairs import neighbours,REGIMES

SCORE_KEYS=['unaligned','align','official','official_angle','nominal','global_angle_delta','locked',
            'shared','free','adaptive','marginal4','marginal16','marginal64','logistic',
            'deleted_nominal','deleted_locked','deleted_shared','deleted_free']
BOOTSTRAP_SEED=6202688
N_BOOT=20000

def auc(y,x):
    y=np.asarray(y,dtype=bool);x=np.asarray(x,float)
    assert np.all(np.isfinite(x))
    n=int(y.sum());m=int((~y).sum())
    if not n or not m:raise ValueError('Need both outcomes')
    return float((rankdata(x)[y].sum()-n*(n+1)*.5)/(n*m))

def summarize_groups(y,z,group):
    return np.array([auc(y[group==k],z[group==k]) for k in np.unique(group)])

def aggregate(P,folder,nrep=None,name='decisions.npz'):
    folder=Path(folder)
    files=sorted(folder.glob('r*/'+name))
    if nrep is not None:
        files=files[:nrep]
        assert len(files)==nrep,folder
    assert len(files)>0,folder
    records=[];parts=[];configs=[]
    for r,f in enumerate(files):
        cfg=json.loads((f.parent/'done.json').read_text())['config']
        assert cfg['rep']==r
        with np.load(f,allow_pickle=False) as data:
            parts.append({key:data[key] for key in data.files})
        records+=json.loads((f.parent/'label.json').read_text())
        configs.append(cfg)
    assert all(c['kind']==configs[0]['kind'] and c['stress']==configs[0]['stress'] and c['seed']==configs[0]['seed'] for c in configs)
    A={key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
    assert all(set(part)==set(A) for part in parts)
    source=np.array([r['source'] for r in records],int)
    target=np.array([r['target'] for r in records],int)
    y=np.array([r['change'] for r in records],int)
    drift=np.array([r['drift'] for r in records])
    repeat=np.array([r['rep'] for r in records],int)
    assert all(len(val)==len(y) for val in A.values()) and len(y)==len(P)*len(files)*8
    groups,group_ids=np.unique(P[:,1:],return_inverse=True,axis=0)
    family=group_ids[source].ravel()
    assert len(groups)==15 and np.array_equal(group_ids[source],group_ids[target])
    assert np.allclose(np.abs(P[target,0]-P[source,0]),.02*y)
    assert np.all(y.reshape(-1,2)==[0,1])
    edge=np.array([len(row)==1 for row in neighbours(P)])[source]
    return dict(raw=A,source=source,target=target,group=family,y=y,edge=edge,
                drift=drift,repeat=repeat,config=configs[0],groups=groups)

def tune(train):
    # The outer split is a physics family. Choose lambda using only other families.
    A=train['raw']; y=train['y']; fam=train['group']
    grid=np.stack([summarize_groups(y,release(A,lam),fam) for lam in LAMBDA_GRID])
    return grid

def fit_rule(train,drop,grid):
    y=train['y']; g=train['group']; A=train['raw']
    keep=(g!=drop)
    cols=np.flatnonzero(np.unique(g)!=drop)
    lam=LAMBDA_GRID[grid[:,cols].mean(1).argmax()]
    X=all_independent(A)
    mdl=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,solver='lbfgs'))
    mdl.fit(X[keep],y[keep])
    scores={k:x for k,x in A.items() if k in SCORE_KEYS}
    scores.update(adaptive=release(A,lam),logistic=mdl.decision_function(X))
    lo={k:float(np.quantile(x[(y==1)&keep],.05,method='lower')) for k,x in scores.items()}
    hi={k:float(np.quantile(x[(y==0)&keep],.95,method='higher')) for k,x in scores.items()}
    return dict(mdl=mdl,lam=lam,lo=lo,hi=hi)

def apply_rule(A,rule):
    scores={k:x for k,x in A.items() if k in SCORE_KEYS and k in rule['hi']}
    scores['adaptive']=release(A,rule['lam'])
    scores['logistic']=rule['mdl'].decision_function(all_independent(A))
    return scores

def cv_scores(train,test):
    A=test['raw']
    grid=tune(train)
    out={};hi={};lo={};penalties=[]
    assert train['config']['kind']==test['config']['kind']
    for k in np.unique(test['group']):
        ix=test['group']==k
        rule=fit_rule(train,k,grid)
        scores=apply_rule({a:v[ix] for a,v in A.items()},rule)
        penalties.append(float(rule['lam']) if np.isfinite(rule['lam']) else 'hard')
        for label,values in scores.items():
            for target,z in [(out,values),(lo,rule['lo'][label]),(hi,rule['hi'][label])]:
                target.setdefault(label,np.full(len(ix),np.nan))[ix]=z
    assert all(np.isfinite(x).all() for d in [out,hi,lo] for x in d.values())
    return out,lo,hi,penalties

def cluster_stats(val,level=.95):
    v=np.asarray(val,float)
    boot=np.random.default_rng(BOOTSTRAP_SEED).integers(len(v),size=(N_BOOT,len(v)))
    alpha=(1.-level)*.5
    return dict(mean=float(v.mean()),interval=np.quantile(v[boot].mean(1),[alpha,1-alpha]).tolist(),
                level=level,n_units=len(v),values=v.tolist())

def effect(y,x1,x2,group,level=.95):
    delta=summarize_groups(y,x1,group)-summarize_groups(y,x2,group)
    out=cluster_stats(delta,level)
    out.update(positive=int((delta>0).sum()),ties=int((delta==0).sum()),negative=int((delta<0).sum()))
    return out

def rates(y,x,h):
    return dict(auc=auc(y,x),n=int(len(y)),fpr=float((x[y==0]>h[y==0]).mean()),
                  tpr=float((x[y==1]>h[y==1]).mean()),
                  fpr_zero=float((x[y==0]>0).mean()),tpr_zero=float((x[y==1]>0).mean()))

def evaluate(test,Z):
    y=test['y']; g=test['group']; A=test['raw']; out,lo,hi,lam=Z
    summary=dict(analysis={k:v for k,v in test['config'].items() if k!='ids'},n=len(y),
       families=test['groups'].tolist(),lambda_heldout=lam,methods={},
       source_recovery=float(np.mean(A['source_best']==test['source'])),
       target_recovery=float(np.mean(A['target_best']==test['target'])))
    subsets={d:test['drift']==d for d in REGIMES}
    subsets.update(edge=test['edge'],interior=~test['edge'])
    for k in SCORE_KEYS:
        if k not in out:continue
        x=out[k];h=hi[k]
        v=rates(y,x,h)
        v['macro_auc']=cluster_stats(summarize_groups(y,x,g))
        v['by_subset']={s:rates(y[ix],x[ix],h[ix]) for s,ix in subsets.items()}
        lower,upper=np.minimum(lo[k],h),np.maximum(lo[k],h)
        decided=(x<lower)|(x>upper)
        v['selective']=dict(fraction=float(decided.mean()),accuracy=float(((x>upper)==y)[decided].mean()) if decided.any() else None)
        v['threshold_median']=float(np.median(h))
        summary['methods'][k]=v
    summary['comparisons']={}
    for a,b in [('free','shared'),('free','nominal'),('adaptive','free'),('logistic','free'),
                ('free','align'),('free','official'),('free','marginal16'),('deleted_free','deleted_shared')]:
        if a in out and b in out:
            summary['comparisons'][a+'-'+b]=effect(y,out[a],out[b],g,.975 if a=='free' and b=='shared' else .95)
    return summary

def compact(title,report):
    print(title,'n',report['n'],'macro-AUC', {k:round(z['macro_auc']['mean'],4) for k,z in report['methods'].items()
               if k in ('official','align','nominal','locked','shared','free','adaptive','marginal16','logistic','deleted_free')},flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--test',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--development',action='store_true')
    a=parser.parse_args()
    P=Library().labels()
    train=aggregate(P,a.train)
    test=aggregate(P,a.test)
    if not a.development:assert train['config']['seed']!=test['config']['seed']
    scores=cv_scores(train,test)
    report=evaluate(test,scores)
    report['exploratory']=a.development
    compact(str(a.test),report)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
