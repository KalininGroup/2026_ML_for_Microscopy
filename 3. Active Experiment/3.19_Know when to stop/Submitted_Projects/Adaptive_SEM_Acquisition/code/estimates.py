"""Pure model stage. Each cache belongs to a named training set. No evaluation labels."""
from pathlib import Path
from itertools import combinations
import hashlib, json, time, sys, platform
import cv2 as cv
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from models import base,combine,desc,fixed,N
from sem_io import layout, label, cost, args

FEATURES=('all','no_margin','no_texture','no_morph','no_interactions')
CS=(1.,.01,100.)
def columns(block,pair):
    drop={'all':[],'no_margin':[0],'no_texture':[4,5,6,8,9,10,12,13,14],
          'no_morph':list(range(15,21)),'no_interactions':[]}[block]
    a=[i for i in range(21) if i not in drop]
    if not pair:return a
    return a+[i+21 for i in a]+([] if block in ('no_margin','no_interactions') else list(range(42,46)))
def subset(x,block,pair):
    return x if block=='all' else np.ascontiguousarray(x[:,columns(block,pair)])
def fit_model(x,y,c):
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500)).fit(x,y)
    assert clf[-1].n_iter_[0]<500
    return clf
def package(p):
    return np.packbits(p>.5).tobytes()
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def image(paths,k,v):
    return np.load(paths['result_1A/D0/images/'+k+'__'+v+'.npy'],allow_pickle=False)
def target(paths,k):
    return (cv.resize(label(paths,k).astype('float32'),(N,N),interpolation=cv.INTER_AREA)>=.5).ravel()
def train_arrays(ids,X,P,Y,seed):
    assert set(Y)==set(ids)
    rng=np.random.default_rng(seed)
    xyz=[[],[],[]]
    for k in sorted(ids):
        choice=rng.choice(N*N,4096,replace=False)
        for buf,z in zip(xyz,(X,P,Y)):buf.append(z[k][choice])
    return [np.concatenate(buf) for buf in xyz]

def estimate(root,out,seeds=(17,*[i for i in range(20) if i!=17])):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    paths,regs=layout(root);ids=sorted(regs)
    specs=sorted({v['specimen'] for v in regs.values()})
    assert len(ids)==12 and len(specs)==3 and all(sum(regs[k]['specimen']==s for k in ids)==4 for s in specs)
    meta={k:{'spec':regs[k]['specimen'],'low':cost(regs[k],'bse_low'),'extra':cost(regs[k],'se_low')} for k in ids}
    X={};P={};A={};hs={}
    for k in ids:
        low=image(paths,k,'bse_low');se=image(paths,k,'se_low')
        X[k]=base(low);P[k]=combine([X[k],base(se)])
        assert X[k].shape==(65536,21) and P[k].shape==(65536,46)
        A[k]=fixed([X[k]])
        hs[k]=[digest(low),digest(se)]
    (out/'image_manifest.json').write_text(json.dumps(dict(versions={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'cv':cv.__version__,'scipy':scipy.__version__},raw_sha256_low_se=hs),indent=2))
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    # A row is a pair of potential outcomes, not permission to select based on the extra view.
    # Scores for a particular training set are reusable only when that exact train set is requested.
    groups=list(combinations(specs,1))+list(combinations(specs,2))
    train_lists={g:sorted(k for k in ids if meta[k]['spec'] in g) for g in groups}
    logs=[];records=[];masks=[];start=time.time()
    with threadpool_limits(limits=1):
        for seed in seeds:
            for g in groups:
                tr=train_lists[g]; te=[k for k in ids if k not in tr]
                assert set(meta[k]['spec'] for k in te).isdisjoint(g)
                Y={k:target(paths,k) for k in tr} # no label read for any predicted region in this fit
                x,p,y=train_arrays(tr,X,P,Y,seed)
                configs=[('all',1.)]
                if seed==17:
                    configs+=[('all',c) for c in CS[1:]]
                    if len(g)==2:configs+=[(f,1.) for f in FEATURES[1:]]
                for block,c in configs:
                    b=fit_model(subset(x,block,False),y,c)
                    j=fit_model(subset(p,block,True),y,c)
                    logs.append(dict(seed=seed,train='|'.join(g),train_ids='|'.join(tr),predict_ids='|'.join(te),block=block,C=c,
                         pixels=len(y),low_features=b.n_features_in_,pair_features=j.n_features_in_,iterations_low=b[-1].n_iter_[0],iterations_pair=j[-1].n_iter_[0]))
                    for k in te:
                        pl=b.predict_proba(subset(X[k],block,False))[:,1]
                        pj=j.predict_proba(subset(P[k],block,True))[:,1]
                        row=dict(seed=seed,train='|'.join(g),spec=meta[k]['spec'],roi=k,block=block,C=c,idx=len(records))
                        for name,arr in zip(('A','B','Cpair'),(A[k],pl,pj)):
                            info=desc(arr);row[name]=info['fraction'];row['s'+name]=info['sensitivity']
                        records.append(row)
                        masks.append(np.stack([np.packbits(arr>.5) for arr in (A[k],pl,pj)]))
            if seed==17 or seed%5==4 or seed==seeds[-1]:
                pd.DataFrame(records).to_csv(out/'estimates.csv',index=False)
                pd.DataFrame(logs).to_csv(out/'fits.csv',index=False)
                np.save(out/'packed.npy',np.stack(masks))
                print('Finished seed',seed,'|',len(logs),'pairs of classifiers | seconds',round(time.time()-start,1),flush=True)
    return records
if __name__=='__main__':estimate(*args())

