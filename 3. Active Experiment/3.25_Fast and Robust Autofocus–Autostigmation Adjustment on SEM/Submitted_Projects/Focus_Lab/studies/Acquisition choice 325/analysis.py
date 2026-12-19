from trial import *
from metrics import contrasts,opportunities
import pandas as pd
def main():
    lockcheck()
    df=pd.read_csv(D/'verified.csv')
    assert df.groupby(['field','site','policy']).size().eq(8).all() and df.field.nunique()==8
    stats=['exact','visited','cost','travel','err','at20']
    means=df.groupby(['policy','field'])[stats].mean().groupby('policy').mean()
    means.to_csv(D/'means.csv')
    print(means.round(4).to_string())
    hits=df.groupby(['field','policy']).exact.sum().unstack()
    hits.to_csv(D/'hits.csv');print(hits.to_string())
    choices=['texture','edges','saturation','adjusted']
    possible=[p for p in arms if p!='high_plain']
    best=means.loc[possible].sort_values(['exact','cost'],ascending=[False,True]).index[0]
    pairs=pd.DataFrame([r for t in choices for r in contrasts(df,t,arms)])
    pairs.to_csv(D/'pairs.csv',index=False)
    opp=pd.DataFrame([opportunities(df,t)for t in choices]).set_index('policy')
    opp.to_csv(D/'opportunity.csv')
    print('Strongest fixed',best)
    print(pairs[pairs.control==best].to_string(index=False))
    print(opp.round(4).to_string())
    for name in choices:
        p=pairs[(pairs.control==best)&(pairs.policy==name)].iloc[0]
        o=opp.loc[name]
        sign=bool(p.net>=.05 and p.positive>=4 and p.omit_min>0 and means.loc[name,'cost']<=means.loc[best,'cost'] and means.loc[name,'exact']>o.expected_global and o.oracle/128-means.loc[best,'exact']>=.10)
        print(name,'passed all thresholds:',sign)
    for t in ['gain_plain','zoom_plain','both_plain','texture']:
        a=pd.DataFrame(contrasts(df,t,['gain_plain','zoom_plain','both_plain','high_plain']))
        print(t,a[['control','wins','losses','positive','negative']].to_dict('split')['data'])
if __name__=='__main__':main()

