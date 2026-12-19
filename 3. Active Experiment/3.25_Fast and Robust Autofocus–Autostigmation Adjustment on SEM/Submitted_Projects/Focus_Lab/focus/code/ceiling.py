"""Offline bounds. No policy receives expert labels or future outcomes."""
from audit_stop import *
def paper(v):
    ref=pd.read_csv(JOB/'clean'/(v+'.csv.gz'),keep_default_na=False).query("split=='date' and cap==25 and rule=='combined'")
    t=read(v);m=len(t)//2
    agg=Counter()
    for r in ref.itertuples():
        p=(r.z,r.x,r.y);path=decode(r.path)
        agg['n']+=1
        obs=set();high=-np.inf;firsts={}
        for i in range(len(path)+1):
            if i:p=add(p,path[i-1])
            if max(map(abs,p))>m:break
            value=t[p[0]+m,p[1]+m,p[2]+m,0]
            high=max(high,value);obs.add(p)
            remaining=r.requests-i-1
            if value<high:continue
            bits=[add(p,d)in obs for d in SIDES]
            axes=sum(bits[k]or bits[k+1]for k in (0,2,4))
            if p==Z:
                firsts.setdefault('expert',remaining)
                firsts.setdefault('expert_after3',max(0,r.requests-max(3,i+1)))
                for k in range(1,axes+1):firsts.setdefault('expert_axes'+str(k),remaining)
            if axes==3 and all(t[tuple(y+m for y in add(p,d))][0]<value for d,ok in zip(SIDES,bits) if ok):
                firsts.setdefault('candidate',remaining)
                if p==Z:firsts.setdefault('oracle',remaining)
        agg.update(firsts)
        if r.outcome=='success':
            assert 'expert'in firsts
            agg['correct']+=1
        else:agg['maximum_no_spoil']+=r.requests-1
        if r.outcome=='success':agg['maximum_no_spoil']+=firsts['expert']
    return dict(volume=v,date=DATES[v],**agg)
