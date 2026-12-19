from common import *
import pandas as pd
def audit():
    p=D/'budgets'
    reports=[]
    for v in VOLS:
        q=pd.read_csv(p/(v+'.csv.gz'),keep_default_na=False)
        h=q.z.max()
        assert len(q)==len(cases(v))*23*7
        assert not q.duplicated(['z','x','y','seed','cap','split','rule']).any()
        assert (q.requests<=q.cap).all()
        assert (q.path.str.len()==(q.requests-1)*2).all()
        assert (q.strict==(q.exact&(q.synthetic==0))).all()
        for row in q[q.cap==20].itertuples():
            pos=np.array([row.z,row.x,row.y])
            seen=not pos.any();ext=0
            for b in bytes.fromhex(row.path):
                i,j,k=b//25-2,b//5%5-2,b%5-2
                assert (i!=0)+(j!=0)+(k!=0)==1 and max(abs(i),abs(j),abs(k))<=2
                pos+=(i,j,k);seen=seen or not pos.any()
                ext+=h<max(map(abs,pos))<=h+2
            assert row.forced==(not pos.any())and row.seen==seen and row.synthetic==ext
            if row.rule!='ppo':assert row.exact==row.forced
        reports.append([v,len(q),int((q.cap==20).sum())])
    print('Recount totals',sum(r[1]for r in reports),sum(r[2]for r in reports))
    z=pd.read_csv(D/'cap_volumes.csv')
    x=z[z['split']=='volume']
    records=[]
    for k in sorted(x.cap.unique()):
        u=x[x.cap==k]
        def tab(rule):return u[u.rule==rule].set_index(['v','date','fold'])
        a=tab('agreement');b=tab('ppo');c=tab('combined')
        diff=a.exact-b.exact
        records.append(dict(cap=k,agreement=a.exact.mean(),ppo=b.exact.mean(),forced=b.forced.mean(),visited=b.seen.mean(),combined=c.exact.mean(),plain=tab('plain').exact.mean(),jump2=tab('jump2').exact.mean(),wins=int((diff>0).sum()),fold_wins=int((diff.groupby('fold').mean()>0).sum()),loo_min=min(diff[diff.index.get_level_values(1)!=d].mean()for d in x.date.unique()),strict=a.strict.mean(),p_strict=b.strict.mean(),c_strict=c.strict.mean(),cost=a.requests.mean(),p_cost=b.requests.mean(),penalty=a.penalized.mean(),p_penalty=b.penalized.mean()))
    t=pd.DataFrame(records)
    t.to_csv(D/'summary_by_cap.csv',index=False)
    print(t.round(4).to_string(index=False))
    print('Date cap 20',z[(z['split']=='date') & (z.cap==20)].groupby('rule')[['exact','strict','requests','exit']].mean())
    print('Volume cap25 completed by 20',x[x.cap==25].groupby('rule').by20.mean())
if __name__=='__main__':audit()

