"""Exploratory internal-null test. See SPLIT_CALIBRATION.md. Only uses observed images in the split."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from analyze_factorial import aggregate,train_dir,REPS,Library,auc,summarize_groups
from generate_profiles import write,array_hash
from registered_eval import PICKS
from registered_dev import OPTIONS
from registered import run,coords
from pairs import axes
from sklearn.linear_model import Ridge

def mix(x,grid,dst):
    j,r=coords(grid,np.clip(dst,grid.min(),grid.max()))
    return x[...,j]*(1-r)+x[...,j+1]*r

def make_pair(S,field):
    # Half-surveys never share observed gate columns.
    e,g=axes('wide')
    b,h=axes(field)
    src=[];tgt=[]
    for q in (0,1):
        src.append(mix(S[...,q::2],g[q::2],g))
        cols=mix(S[...,1-q::2],g[1-q::2],h)
        tgt.append(mix(cols.transpose(0,2,1),e,b).transpose(0,2,1))
    return np.concatenate(src),np.concatenate(tgt)

def roughness(X,axis):
    # Normalized residual left when an interior row is replaced by the mean of its neighbors.
    dev=.5*np.diff(X.astype(float),n=2,axis=axis)
    return np.mean(dev*dev,axis=(1,2))/np.maximum(np.var(X,axis=(1,2)),1e-14)

def load(a,labels,arm,field):
    dev=arm=='dev'
    base=train_dir(a.root,field) if dev else a.root/'confirm'/arm/field
    n=2 if dev else REPS[arm]
    obs=aggregate(labels,base,n)
    rows=[]
    for i in range(n):
        pos=base/('r%03d'%i)
        fr=a.dev/(field+'_'+PICKS[field])/('r%03d.npz'%i) if dev else a.register/('%s_%03d_%s.npz'%(arm,i,field))
        S=np.load(pos/'survey.npy',allow_pickle=False)
        T=np.load(pos/'target.npy',allow_pickle=False)
        with np.load(fr,allow_pickle=False) as rec:d=rec['matched']
        if not dev:
            c=json.loads(fr.with_suffix('.json').read_text())['config']
            assert c['src']==array_hash(S) and c['dst']==array_hash(T)
        cfg=dict(survey=array_hash(S),target=array_hash(T),matched=array_hash(d),field=field,settings=OPTIONS[PICKS[field]])
        cache=a.out/('%s_%03d_%s.npz'%(arm,i,field))
        info=cache.with_suffix('.json')
        if not (cache.exists() and info.exists()):
            X,Y=make_pair(S,field)
            z,meta=run(X,Y,np.arange(len(X)),field,devices=a.gpus,batch=a.batch,**OPTIONS[PICKS[field]])
            baseline=z['matched'].reshape(2,-1)
            assert baseline.shape==(2,len(S))
            src=roughness(S,axis=1)
            F=np.column_stack([d,np.repeat(baseline.mean(0),8),roughness(T,2),np.repeat(src,8),roughness(T,1)])
            assert np.isfinite(F).all() and (F>=0).all()
            np.savez_compressed(cache,features=F,directional=baseline)
            write(info,dict(config=cfg,stats=meta))
        assert json.loads(info.read_text())['config']==json.loads(json.dumps(cfg))
        with np.load(cache,allow_pickle=False) as data:
            rows.append(np.log(np.maximum(1e-7,data['features'])))
    return obs,np.concatenate(rows)

def calibrate(data,F):
    slopes={}
    for k in range(15):
        tr=(data['group']!=k)&(data['y']==0)
        x=F[tr,1:];y=F[tr,0]
        u=x.mean(0);v=x.std(0)
        assert np.min(v)>0
        coef=Ridge(alpha=1.).fit((x-u)/v,y).coef_/v
        slope=np.linalg.lstsq(x[:,:1]-u[0],y-y.mean(),rcond=None)[0][0]
        for name,c in [('raw',np.zeros(4)),('ratio',np.array([1.,0.,0.,0.])),
                       ('slope',np.array([slope,0.,0.,0.])),('roughness',coef)]:
            high=float(np.quantile(y-x@c,.95,method='higher'))
            slopes.setdefault(name,[]).append(dict(weights=c.tolist(),high=high,n_null=len(y)))
    return slopes

def score(data,F,rules):
    y=data['y'];g=data['group']
    out={}
    for name,r in rules.items():
        w=np.array([v['weights'] for v in r]);cut=np.array([v['high'] for v in r])
        z=F[:,0]-np.sum(F[:,1:]*w[g],axis=1)-cut[g]
        pred=z>0.
        fam=summarize_groups(y,z,g)
        out[name]=dict(macro=float(fam.mean()),by_family=fam.tolist(),pooled=auc(y,z),
                       false=int(pred[y==0].sum()),true=int(pred[y==1].sum()),n_null=int(sum(y==0)),n_alt=int(sum(y==1)),
                       fpr=float(pred[y==0].mean()),tpr=float(pred[y==1].mean()))
    return out

def main():
    parser=argparse.ArgumentParser()
    for k in ('root','dev','register','out'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--fields',nargs='+',default=['bias33','zoom'])
    parser.add_argument('--tasks',nargs='+',default=list(REPS))
    a=parser.parse_args()
    a.gpus=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    labels=Library().labels()
    for field in a.fields:
        tr,X=load(a,labels,'dev',field)
        rules=calibrate(tr,X)
        write(a.out/('fitted_'+field+'.json'),rules)
        for arm in a.tasks:
            data,F=load(a,labels,arm,field)
            out=score(data,F,rules)
            original=json.loads((a.register/('result_'+arm+'_'+field+'.json')).read_text())['methods']['matched']
            for key in ('macro','fpr','tpr'):np.testing.assert_allclose(out['raw'][key],original[key],atol=1.e-12,rtol=0.)
            write(a.out/('summary_'+arm+'_'+field+'.json'),out)
            print(field,arm,[(k,round(v['macro'],4),round(v['fpr'],4),round(v['tpr'],4)) for k,v in out.items()],flush=True)
if __name__=='__main__':main()
