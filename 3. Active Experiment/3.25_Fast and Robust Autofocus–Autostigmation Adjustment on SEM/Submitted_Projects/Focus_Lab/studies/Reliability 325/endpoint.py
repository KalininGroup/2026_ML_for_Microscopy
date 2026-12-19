"""Exploratory ablation. Retrain on classical terminal states after observing poor prefix calibration. No stop intervention."""
from reliability import *
from rank import retained
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss
def task(g):
    cols=[i for i in range(31) if i not in (6,7,8)]
    def terminal(v):
        ix=arr(v,'index');ix=ix[ix[:,3]==1]
        z=ix[:,1]+ix[:,2]-1
        keep=table(v).iloc[ix[:,0]].exit.values==0
        z=z[keep]
        return arr(v,'X')[z][:,cols],arr(v,'y')[z]
    X,y=[np.concatenate(t) for t in zip(*(terminal(v) for v in g['train']))]
    clf=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.13,early_stopping=False,random_state=940).fit(X,y)
    records=[]
    for v in g['val']:
        df=table(v);ix=arr(v,'index')
        idx=pd.Series(ix[:,1]+ix[:,2]-1,index=ix[:,0])
        b=df[(df.split=='date')&(df.arm=='agreement')&(df.cap==25)&(df.exit==0)].copy()
        z=arr(v,'X')[idx.loc[b.index].values][:,cols]
        b['terminal']=clf.predict_proba(z)[:,1]
        b['constant']=float(y.mean())
        z0,_=terminal(v)
        drift=(z.mean(0)-z0.mean(0))/np.maximum(np.sqrt(.5*(z.var(0)+z0.var(0))),1.e-6)
        b['shift']=np.max(abs(drift))
        q=pd.read_csv(R/'results'/f'{v}_risk.csv.gz').query("split=='date' and exit==0")
        b=b.merge(q[['z','x','y','seed','learned','curve']],on=['z','x','y','seed'],validate='one_to_one')
        b[['volume','date','seed','z','x','y','exact','terminal','learned','curve']].to_csv(R/'endpoint'/f'{v}.csv.gz',index=False)
        for k,r in b.groupby('seed'):
            for arm in ['terminal','learned','curve','constant']:
                p=r[arm].values;Y=r.exact.values
                records.append(dict(volume=v,date=DATES[v],arm=arm,seed=k,brier=brier_score_loss(Y,p),risk=retained(p,1-Y),accepted=(p>=.9).mean(),false_accept=((p>=.9)&(Y==0)).mean(),shift=r['shift'].iloc[0],mean_estimate=p.mean(),success=Y.mean()))
    return records
if __name__=='__main__':
    (R/'endpoint').mkdir()
    with ProcessPoolExecutor(4)as pool:
        a=pd.DataFrame([row for rows in pool.map(task,groups()['date'])for row in rows])
    a.to_csv(R/'terminal.csv',index=False)
    print(a.groupby('arm').mean(numeric_only=True).round(4).to_string())

