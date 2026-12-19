from pathlib import Path
import pandas as pd,numpy as np
from common import D
def summary(df):
    cols=['exact','strict','by20','cost','exit']
    mean=df.groupby(['v','date','arm'])[cols].mean().reset_index()
    base=mean[mean.arm=='baseline'].set_index(['v','date'])[cols]
    out=[]
    for arm,a in mean.groupby('arm'):
        if arm=='baseline':continue
        d=a.set_index(['v','date'])[cols]-base
        days=d.groupby('date').mean()
        leave=[d[d.index.get_level_values(1)!=k].exact.mean() for k in days.index]
        diff=d['exact'];weak=diff.loc[['vol_14','vol_16','vol_21','vol_24','vol_35']].mean()
        out.append(dict(arm=arm,exact=diff.mean(),strict=d.strict.mean(),exit=d.exit.mean(),cost=d.cost.mean(),by20=d.by20.mean(),positive_dates=(days.exact>0).sum(),vol_wins=(diff>1e-12).sum(),vol_loss=(diff< -1e-12).sum(),weak=weak,other=(diff.sum()-5*weak)/35,omit_min=min(leave),worst=days.exact.min()))
    return pd.DataFrame(out)
if __name__=='__main__':
    prefix=pd.concat([pd.read_csv(x)for x in (D/'prefix').glob('*.csv')]).replace({'arm':{'agreement':'baseline'}})
    routes=pd.read_csv(D/'routes.csv').rename(columns={'rule':'arm'})
    for k,data in [('speed',prefix),('route',routes)]:
        assert data.groupby('arm').n.sum().eq(76038).all()
        ans=summary(data);ans.to_csv(D/(k+'_change.csv'),index=False)
        print(k,ans.round(4).to_string(index=False))
    for part in (D/'sim').iterdir():
        if len(list(part.glob('*.csv')))!=8 or any(p.stat().st_size==0 for p in part.glob('*.csv')):continue
        sim=pd.concat([pd.read_csv(x)for x in part.glob('*.csv')])
        sim['exact']=sim.outcome=='success'
        sim['improved']=sim.error<sim[['z','x','y']].abs().sum(axis=1)
        if len(sim)!=512:continue
        print(part.name, len(sim))
        sums=sim.groupby(['field','mag','rule'])[['exact','error','improved','requests']].mean()
        sums.to_csv(D/('sim'+part.name+'.csv'))
        print(sums.groupby('rule').mean().round(4))
        print(sums.exact.unstack().to_string())

