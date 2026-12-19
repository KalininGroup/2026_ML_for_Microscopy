from study import *
import pandas as pd
def cat(folder,ext='*.csv'):
    return pd.concat([pd.read_csv(x) for x in sorted((D/folder).glob(ext))],ignore_index=True)
def score():
    simple=cat('classical','*.csv.gz')
    assert len(simple)==25346*4
    simple.groupby(['name','v'])[['native','exact','requests','charged','needs','strict']].mean().groupby('name').mean().to_csv(D/'classical_all.csv')
    light=cat('light')
    keep=[]
    for f in FOLDS:
        for name,g in light.groupby('name'):
            t=g[g.v.isin(f['train'])].groupby('config')[['native','requests']].mean().reset_index()
            best=t.sort_values(['native','requests','config'],ascending=[False,True,True]).iloc[0]
            keep.append(g[(g.v.isin(f['val']))&(g.config==best.config)])
    ix=pd.DataFrame([[v,*s]for v in VOLS for s in sample(v)],columns=['v','z','x','y'])
    methods=[simple.merge(ix),*keep,cat('heavy'),cat('map'),cat('cnn'),cat('dagger')]
    t=pd.concat(methods,ignore_index=True)
    label=['v','z','x','y']
    assert not t.duplicated([*label,'name']).any()
    assert len(t.name.unique())==13 and len(t.merge(ix,on=label))==len(t)==13*480
    t.to_csv(D/'screen_episodes.csv',index=False)
    subset=[]
    for v in VOLS:
        q=pd.read_csv(L/'paths'/(v+'.csv.gz'),dtype={'path':str},keep_default_na=False).rename(columns={'volume':'v','arm':'name'})
        x=q[(q.split=='volume')&(q.cap==25)].merge(ix,on=label).copy()
        subset.append(x)
    a=pd.concat(subset)
    b=a.groupby(['name',*label])[['exact','strict','requests']].mean().reset_index()
    b['charged']=b.requests;b['native']=b.exact
    assert b.groupby('name').size().eq(480).all()
    z=pd.concat([t,b],ignore_index=True)
    g=z.groupby(['name','v'])[['native','requests','charged','exact','strict']].mean()
    g.to_csv(D/'screen_volumes.csv')
    out=g.groupby('name').mean()
    print(out.sort_values('exact',ascending=False).round(4).to_string())
    out.to_csv(D/'screen_summary.csv')
if __name__=='__main__':score()

