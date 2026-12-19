from study import *
import pandas as pd
from statistics325 import summarize_delta
def report():
    a=pd.read_csv(D/'equal_cost.csv').groupby(['v','date','cap','reserve']).mean(numeric_only=True).reset_index()
    b=pd.read_csv(V/'cap_volumes.csv').query('rule=="ppo" and cap in (20,25)')[['v','date','cap','forced','fold']]
    q=a.merge(b,on=['v','date','cap'],validate='many_to_one')
    assert len(q)==240
    q['exact_gain']=q.MS-q.base;q['vs_landing']=q.MS-q.forced;q['strict_gain']=q.MS_strict-q.base_strict
    q['saving']=q.base_cost-q.cost;q['vs_random']=q.MS-q.equal_cost
    q.to_csv(D/'graft_by_volume.csv',index=False)
    m=[]
    for (cap,res),g in q.groupby(['cap','reserve']):
        for k in ['exact_gain','vs_landing','strict_gain','saving','vs_random']:
            for group in ['fold','date']:
                m.append(dict(cap=cap,reserve=res,volumes_positive=int(sum(g[k]>0)),volume_min=g[k].min(),**summarize_delta(g,group,'PPO',k)))
    j=pd.DataFrame(m)
    j.to_csv(D/'graft_stats.csv',index=False)
    print(j[(j.reserve==2)&(j.group=='fold')][['cap','metric','avg','volumes_positive','volume_min','low','high','omit_min','omit_max']].round(5).to_string(index=False))
    assert j[(j.reserve==2)].volumes_positive.eq(40).all()
    # Full matched dates. Focus on the direct comparators on all starts, no pilot substitutions.
    r=pd.read_csv(D/'travel_volumes.csv').query("cap==25 and arm!='ong1997'")
    z=pd.read_csv(D/'stop_volumes.csv').query('split=="date" and cap==25 and arm=="agreement"')
    e=z.merge(r,on=['v','date','cap'],suffixes=('_ours','_other'))
    out=e.groupby(['date','arm_other'])[['exact','sequential','native','strict_ours','strict_other']].mean()
    out.to_csv(D/'classical_dates.csv')
    print((out.exact-out.sequential).min(),(out.strict_ours-out.strict_other).min())
if __name__=='__main__':report()

