"""Fit a three-position focus bracket on recorded frames only."""
from pathlib import Path
import numpy as np,os,json,csv,hashlib,warnings
from concurrent.futures import ProcessPoolExecutor
from signals import DATA,WORK,VOLS,DATES,DATESPLIT,FOLDS,read,scalar_frame,predict
from dual import mag,cells
from episodes import cases
W=Path(__file__).parent
ROOT=WORK/'incremental-v1'
def groups():
    return {'date':DATESPLIT,'volume':FOLDS,'dual':list(cells())}
def bracket(v,mode):
    a=read(v)[2:-2,2:-2,2:-2]
    h=len(a)//2
    if mode=='scalar':a=scalar_frame(a)
    x=a[1:-1,:,:,1:]
    features=np.concatenate([a[:-2,:,:,1:]-x,a[2:,:,:,1:]-x],axis=-1)
    y=h-np.indices(a.shape[:3]).transpose(1,2,3,0)[1:-1]
    return features.reshape(-1,features.shape[-1]),y.reshape(-1,3)
def path(name,k,mode,seed):
    return ROOT/'weights'/f'{name}_{k}_{mode}_{seed}.npz'
def jobs():
    for name,folds in groups().items():
        for f in folds:
            for mode in (['full','scalar']if name=='date' else ['full']):
                for seed in ([325,326,327] if mode=='full' and name!='dual' else [325]):
                    yield name,f,mode,seed
def fit(job):
    from sklearn.preprocessing import StandardScaler
    from sklearn.neural_network import MLPRegressor
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    name,f,mode,seed=job
    train=f['train'];val=f['val']
    assert not set(train)&set(val)
    if name!='volume':assert not {DATES[v] for v in train}&{DATES[v] for v in val}
    if name=='dual':assert not {mag[v]for v in train}&{mag[v]for v in val}
    x,y=[np.concatenate(z)for z in zip(*(bracket(v,mode) for v in train))]
    norm=StandardScaler().fit(x)
    model=MLPRegressor(hidden_layer_sizes=(64,32),activation='tanh',solver='adam',batch_size=512,
        learning_rate_init=.003,random_state=seed,max_iter=480,tol=.0002,n_iter_no_change=18,early_stopping=False)
    with threadpool_limits(1),warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(np.clip(norm.transform(x),-6,6),y)
        assert all(issubclass(a.category,ConvergenceWarning)for a in caught)
    np.savez(path(name,f['fold'],mode,seed),mu=norm.mean_,sd=norm.scale_,train=train,test=val,
       loss=model.loss_curve_,**{'W'+str(j):a for j,a in enumerate(model.coefs_)},
       **{'b'+str(j):a for j,a in enumerate(model.intercepts_)})
    return dict(split=name,fold=f['fold'],mode=mode,seed=seed,rows=len(x),epochs=int(model.n_iter_),
       warning=bool(caught),loss=float(model.loss_curve_[-1]))
def load(v,name,mode,seed):
    f=next(g for g in groups()[name] if v in g['val'])
    with np.load(path(name,f['fold'],mode,seed))as t:record=dict(t)
    assert set(record['train'])==set(f['train']) and set(record['test'])==set(f['val'])
    return record
def sha(f):
    with open(f,'rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
