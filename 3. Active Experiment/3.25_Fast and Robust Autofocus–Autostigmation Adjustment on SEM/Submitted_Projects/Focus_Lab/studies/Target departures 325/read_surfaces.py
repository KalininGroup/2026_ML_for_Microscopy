from basis import *
import pandas as pd
def summarize():
    f=pd.read_csv(D/'surfaces.csv').rename(columns={'clip':'clip_fraction'})
    keys=['field','view','source']
    out=[]
    for group,g in f.groupby(keys):
        d=dict(zip(keys,group))
        pivot=g.pivot(index='rep',columns='idx',values='weak')
        assert len(pivot.columns)==7 and pivot.notna().all().all()
        delta=pivot[0].to_numpy()[:,None]-pivot.values[:,1:]
        means=delta.mean(0)
        d.update(n=len(pivot),margin=means.min(),higher=int(sum(means<0)),positive=int(means.min()>0),avg=means.mean(),clip=g[g.idx==0].clip_fraction.mean(),trace_margin=g[g.idx==0].trace.mean()-g[g.idx!=0].groupby('idx').trace.mean().max())
        d.update(zplus=means[0],zminus=means[1],multi_margin=g[g.idx==0].multi.mean()-g[g.idx!=0].groupby('idx').multi.mean().max())
        if len(pivot)>1:
            sd=delta.std(0,ddof=1)
            dp=np.divide(means,sd,out=np.full_like(means,np.nan),where=sd>0)
            d['separation']=np.nanmedian(dp)if np.isfinite(dp).any()else None
        out.append(d)
    m=pd.DataFrame(out);m.to_csv(D/'margins.csv',index=False)
    print(m.groupby(['view','source'])[['positive','higher','avg','clip']].agg({'positive':'sum','higher':'sum','avg':'median','clip':'median'}).round(5).to_string())
    print(m[m.source=='frame'].pivot(index='field',columns='view',values='margin').round(5).to_string())
if __name__=='__main__':summarize()

