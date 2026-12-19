from evaluate import D,ARMS,check
import pandas as pd
def summarize(q,tag):
    keys=['field','mag','start']
    assert q.groupby(keys).size().eq(len(ARMS)).all()
    cols=['exact','requests','paid','at20','travel','double','err','visited']
    g=q.groupby(['rule','field','mag'])[cols].mean()
    g.to_csv(D/(tag+'_cells.csv'))
    by=g.groupby(['rule','field']).mean()
    overall=by.groupby('rule').mean().loc[ARMS]
    c=q.groupby('rule')[['veto','proposals','toward','cue_correct','cue_axes']].sum()
    overall['veto_rate']=c.veto/c.proposals
    overall['net_toward']=c.toward/c.proposals
    overall['cue_toward']=c.cue_correct/c.cue_axes
    overall.to_csv(D/(tag+'_aggregate.csv'))
    print(tag,overall.round(4).to_string())
    print(g.exact.unstack('rule').to_string())
    p=q.pivot(index=keys,columns='rule',values='exact')
    comparisons=[]
    for arm in [r for r in ARMS if r!='auto']:
        v=p.auto-p[arm]
        byfield=v.groupby(level='field').mean()
        omits=[byfield.drop(index=i).mean()for i in byfield.index]
        comparisons.append(dict(versus=arm,wins=(v==1).sum(),losses=(v==-1).sum(),gap=v.mean(),
                             positive=(byfield>0).sum(),omit_min=min(omits),omit_max=max(omits)))
    df=pd.DataFrame(comparisons).set_index('versus')
    print(df.round(5))
    df.to_csv(D/(tag+'_contrasts.csv'))
    strongest=overall.loc[['agreement','flip','plain']].sort_values(['exact','requests'],ascending=[False,True]).index[0]
    a=df.loc[strongest]
    v=g.exact.unstack('rule')
    extreme=(v.auto.isin([0,1]) & v.plain.isin([0,1])).sum()
    print('Strongest',strongest,'extreme pairs',extreme,'pass',
          bool(a.gap>=.05 and a.positive>=3 and a.omit_min>0 and overall.loc['auto','requests']<=overall.loc[strongest,'requests']
               and df.loc['negated','gap']>0 and df.loc['sham','gap']>0 and extreme<6))
if __name__=='__main__':
    check()
    d=pd.read_csv(D/'verified.csv')
    for s,q in d.groupby('slice'):summarize(q,s)

