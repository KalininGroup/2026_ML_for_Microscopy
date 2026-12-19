"""Replay exact and capped budgets independently inside each held specimen."""
import numpy as np,pandas as pd
from pathlib import Path
from itertools import combinations
import sys
p=Path(sys.argv[1] if len(sys.argv)>1 else 'recomputed')
r=pd.read_csv(p/'roi.csv',float_precision='round_trip')
out=[];details=[]
for (seed,h),group in r.groupby(['seed','specimen']):
    def tab(m):return group[group.method==m].set_index('roi').sort_index()
    b=tab('replace_C_by_B');c=tab('C_all')
    assert len(b)==len(c)==4 and b.index.equals(c.index)
    gate=np.minimum(b.d_pp/10,b.s_pp/5)
    order=gate.sort_values(ascending=False,kind='stable').index
    for i,k in enumerate(order):
        details.append(dict(seed=seed,held=h,roi=k,rank=i+1,gate=gate[k],baseline_pp=b.loc[k,'mae_pp'],C_pp=c.loc[k,'mae_pp'],extra_us=c.loc[k,'extra_cost']))
    def score(sel):
        chosen=b.index.isin(sel)
        def val(col):return np.where(chosen,c[col],b[col])
        return np.array([val('mae_pp').mean(),val('iou').mean(),val('wrong').sum(),len(sel),val('extra_cost').sum(),b.low_cost.sum()])
    for k in range(5):
        top=list(order[:k])
        cap=[i for i in top if gate[i]>1]
        for method,x in [('exact',score(top)),('cap',score(cap)),('uniform',np.mean([score(a) for a in combinations(b.index,k)],axis=0))]:
            out.append([seed,h,k,method,*x])
df=pd.DataFrame(out,columns='seed held k method mae_pp iou wrong SE extra_us base_us'.split())
df.to_csv(p/'budget_folds.csv',index=False)
pd.DataFrame(details).to_csv(p/'budget_ranks.csv',index=False)
t=df.groupby(['method','seed','k']).agg(dict(mae_pp='mean',iou='mean',wrong='sum',SE='sum',extra_us='sum',base_us='sum')).reset_index()
t['relative_cost']=1+t.extra_us/t.base_us
t['scan_s']=(t.base_us+t.extra_us)/1e6
t.to_csv(p/'budget_seeds.csv',index=False)
agg=t.groupby(['method','k'])[['SE','mae_pp','iou','wrong','relative_cost','scan_s']].agg(['mean','std'])
agg.columns=['_'.join(x) for x in agg.columns]
agg.to_csv(p/'budgets.csv')
print(agg.round(5).to_string())
for m,k,name in [('exact',0,'replace_C_by_B'),('exact',4,'C_all'),('cap',1,'adaptive')]:
    g=t[(t.method==m)&(t.k==k)]
    assert np.allclose(g.mae_pp,r[r.method==name].groupby('seed').mae_pp.mean())
