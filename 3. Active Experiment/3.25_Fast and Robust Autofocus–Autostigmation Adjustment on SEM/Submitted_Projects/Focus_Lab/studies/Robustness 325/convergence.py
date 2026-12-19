"""Post-fit optimizer convergence check on flagged jobs only. Same split, initial seed and tolerance."""
from study import *
import grouped,learn,inspect
from threadpoolctl import threadpool_limits
import pandas as pd
def task(job):
    from sklearn.neural_network import MLPRegressor
    from sklearn.exceptions import ConvergenceWarning
    import warnings
    from sklearn.preprocessing import StandardScaler
    name,i,train,val=job
    idx=100+i+10*int(name=='mag')
    ref=D/'refit/weights'/f'volume_{idx}_full_325.npz'
    X,Y=[np.concatenate(t)for t in zip(*(learn.bracket(v,'full') for v in train))]
    norm=StandardScaler().fit(X)
    model=MLPRegressor(hidden_layer_sizes=(64,32),activation='tanh',solver='adam',batch_size=512,
        learning_rate_init=.003,random_state=325,max_iter=1440,tol=.0002,n_iter_no_change=18,early_stopping=False)
    with threadpool_limits(1),warnings.catch_warnings(record=True)as w:
        warnings.simplefilter('always');model.fit(np.clip(norm.transform(X),-6,6),Y)
        assert all(issubclass(a.category,ConvergenceWarning)for a in w)
    with np.load(ref)as src:
        assert set(src['train'])==set(train)
        np.testing.assert_allclose(src['loss'],model.loss_curve_[:480],rtol=1.e-7,atol=1.e-7)
    net=dict(mu=norm.mean_,sd=norm.scale_,**{'W'+str(j):a for j,a in enumerate(model.coefs_)},**{'b'+str(j):a for j,a in enumerate(model.intercepts_)})
    np.savez(D/'sensitivity'/ref.name,**net,loss=model.loss_curve_,train=train,test=val)
    M=grouped.matrix(train)
    out=[]
    for v in val:
        a=read(v);m=len(a)//2
        def frame(p,t):return a[tuple(q+m for q in p)]
        for s in cases(v):
            for rule in ('agreement','combined'):
                result,n,ext,err,path=compare(s,m-2,frame,net,25,rule,M)
                out.append(dict(split=name,group=i,v=v,arm=rule,z=s[0],x=s[1],y=s[2],exact=int(result=='success'),strict=int(result=='success' and not ext),requests=n,path=path))
    save('sensitivity/'+name+str(i)+'.csv',out)
    return dict(block=name+str(i),epochs=model.n_iter_,warning=bool(w),loss=model.loss_curve_[-1])
if __name__=='__main__':
    flags={s['group']for s in json.loads((D/'refit/folds.json').read_text())if s['details']['warning']}
    (D/'sensitivity').mkdir()
    with ProcessPoolExecutor(2)as pool:
        out=[]
        for r in pool.map(task,[j for j in grouped.jobs()if j[0]+str(j[1])in flags]):
            out.append(r);print(r,flush=True)
    save('convergence.csv',out)
    g=pd.concat(pd.read_csv(p) for p in (D/'sensitivity').glob('*.csv'))
    g.groupby(['split','group','arm','v'])[['exact','strict','requests']].mean().groupby(['split','group','arm']).mean().to_csv(D/'convergence_summary.csv')

