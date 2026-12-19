from study import *
import pandas as pd
def summarize_delta(df,group,key,metric):
    d=df.groupby(group)[metric].agg(['sum','size','mean'])
    m=d['sum'].to_numpy();n=d['size'].to_numpy()
    a=m.sum()/n.sum()
    rng=np.random.default_rng(35862)
    idx=rng.integers(len(d),size=(20000,len(d)))
    q=np.quantile(m[idx].sum(1)/n[idx].sum(1),[.025,.975])
    loo=(m.sum()-m)/(n.sum()-n)
    perm=np.array(list(itertools.product((-1,1),repeat=len(d))))@m/n.sum()
    return dict(test=key,metric=metric,group=group,n=len(m),avg=a,positive=sum(m>1e-10),negative=sum(m< -1e-10),worst=d['mean'].min(),low=q[0],high=q[1],omit_min=loo.min(),omit_max=loo.max(),flip=np.mean(abs(perm)>=abs(a)-1e-12))
def loadall(sub,suffix='*.csv.gz'):
    return pd.concat([pd.read_csv(x)for x in sorted((D/sub).glob(suffix))],ignore_index=True)
def stop():
    x=loadall('stops')
    for s in ['six','bracket']:
        x[s+'_n']=x[s+'_at'].where(x[s+'_at']>0,x.requests)
        x[s+'_gain']=((x[s+'_ok']==1)&(x.exact==0)).astype(int)
        x[s+'_loss']=((x[s+'_ok']==0)&(x.exact==1)).astype(int)
        x[s+'_fire']=(x[s+'_at']>0).astype(int)
    cols=['exact','strict','seen','pass_by','timeout','oracle_cost','requests','travel','exit']+[k+p for k in ('six','bracket')for p in ('_fire','_ok','_strict','_n','_gain','_loss')]
    assert (x.seen==x.exact+x.pass_by+x.timeout).all()
    x['range']=pd.cut(x.start_radius,[-1,1,2,3,6],labels=['0-1','2','3','4-5'])
    r=x.groupby(['split','cap','arm','range','v','seed'],observed=True)[cols[:9]].mean().reset_index()
    r.groupby(['split','cap','arm','range'],observed=True)[cols[:9]].mean().to_csv(D/'distance.csv')
    s=x.groupby(['split','cap','arm','v','date','seed'])[cols].mean().reset_index()
    s.groupby(['split','cap','arm','seed'])[cols[:9]].mean().to_csv(D/'seed.csv')
    a=s.groupby(['split','cap','arm','v','date'])[cols].mean().reset_index()
    a['fold']=a.v.map({v:q['fold']for q in FOLDS for v in q['val']})
    a['oracle_gain']=a.seen-a.exact
    a.to_csv(D/'stop_volumes.csv',index=False)
    b=a.groupby(['split','cap','arm'])[cols+['oracle_gain']].mean()
    b.to_csv(D/'stop.csv')
    old=pd.read_csv(V/'cap_means.csv')
    for _,q in old.iterrows():
        if q.cap in (20,25) and q.rule in ('agreement','combined','plain','ppo'):
            check=b.loc[(q.split,q.cap,q.rule)]
            assert abs(check.exact-q.exact)<1e-8 and abs(check.seen-q.seen)<1e-8,(q,check)
    print(b.loc['volume'][['exact','strict','seen','pass_by','timeout','requests','six_ok','bracket_ok']].round(4))
    comparisons=[];out=[]
    for sp,group in [('volume','fold'),('date','date')]:
        for cap in (20,25):
            for other,c in [('combined',cap),('plain',cap)]+([('ppo',cap)]+([('ppo',25)]if cap==20 else [])if sp=='volume'else []):
                key=f'{sp}_{cap}_{other}{c}'
                def subset(method,k):
                    return a[(a.split==sp)&(a.cap==k)&(a.arm==method)].set_index('v')
                p=subset('agreement',cap);r=subset(other,c)
                keys=['exact','strict','seen','requests','travel','exit']
                dd=p[keys]-r[keys];assert len(dd)==40 and not dd.isna().any().any()
                dd[group]=p[group];dd['name']=key;dd['v']=dd.index
                for m in keys:comparisons.append(summarize_delta(dd,group,key,m))
                out.append(dd)
    save('paired.csv',comparisons)
    pd.concat(out).to_csv(D/'changes.csv',index=False)
def ablate():
    df=loadall('ablation')
    cols=['exact','strict','requests','exit','travel','double','err']
    base=df[df.variant=='m111'].set_index(['v','seed','z','x','y'])
    assert len(base)==76038 and base.index.is_unique and len(df)==len(base)*14
    ref=df[['v','seed','z','x','y','variant','exact','path']].join(base[['exact','path']].rename(columns={'exact':'ref','path':'old'}),on=['v','seed','z','x','y'])
    df['wins']=(ref.exact>ref.ref).astype(int);df['losses']=(ref.exact<ref.ref).astype(int);df['changed']=(ref.old!=ref.path).astype(int)
    a=df.groupby(['v','date','variant'])[cols+['wins','losses','changed']].mean().reset_index()
    a['hard']=a.v.isin(['vol_14','vol_16','vol_21','vol_24','vol_35'])
    a.to_csv(D/'ablation_volumes.csv',index=False)
    a.groupby(['hard','variant'])[cols+['wins','losses','changed']].mean().to_csv(D/'difficult.csv')
    b=a.groupby('variant')[cols+['wins','losses','changed']].mean()
    b.to_csv(D/'ablation_summary.csv');print(b.round(5))
    pairs=[]
    for key in a.variant.unique():
        q=a[a.variant==key].set_index(['v','date'])[cols]-a[a.variant=='m111'].set_index(['v','date'])[cols]
        q=q.reset_index()
        for m in ('exact','strict','requests'):pairs.append(summarize_delta(q,'date',key,m))
    save('ablate_tests.csv',pairs)
    q=df[df.variant.isin(['rescue','opposite','two','reverse_two'])]
    q.groupby(['variant','v'])[['wins','losses','changed']].sum().to_csv(D/'probe_counts.csv')
def refit():
    a=loadall('refit','*.csv')
    cols=['exact','strict','exit','requests']
    q=a.groupby(['split','group','v','arm'])[cols].mean().reset_index()
    q.to_csv(D/'refit_volumes.csv',index=False)
    v=q.groupby(['split','group','arm'])[cols].mean()
    print(v.round(4));v.to_csv(D/'refit_summary.csv')
if __name__=='__main__':
    for s in sys.argv[1:]:dict(stop=stop,ablate=ablate,refit=refit)[s]()

