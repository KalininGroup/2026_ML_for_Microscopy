from focus_audit import *
from collections import Counter
def summarize(v):
    ref=pd.read_csv(OUT/'clean'/(v+'.csv.gz'),keep_default_na=False).query("cap==25 and split=='date' and rule in ['agreement','combined','jump2']")
    data={a:g.reset_index(drop=True)for a,g in ref.groupby('rule')}
    a=data['agreement'];b=data['combined'];j=data['jump2']
    table=read(v);m=len(table)//2
    hist=Counter();reasons=Counter()
    for i,r in enumerate(a.itertuples()):
        if r.outcome=='success':continue
        pos=np.cumsum([(r.z,r.x,r.y)]+decode(r.path),axis=0)
        end=pos[-1]
        q=np.vstack((np.eye(3,dtype=int),-np.eye(3,dtype=int)))+end
        if r.outcome=='left_area':why='exit'
        elif (pos==0).all(1).any():why='left expert'
        elif abs(q).max()>m:why='outer margin'
        elif all(table[tuple(p+m)][17]<table[tuple(end+m)][17]for p in q):why='strict local peak'
        else:why='other'
        hist[(why,tuple(map(int,end)))]+=1
        reasons[why]+=1
    common=hist.most_common(1)
    return dict(volume=v,date=DATES[v],total=len(a),failures=sum(reasons.values()),prior_correct=int(((a.outcome!='success')&(b.outcome=='success')).sum()),jump_correct=int(((a.outcome!='success')&(j.outcome=='success')).sum()),common=common[0][0][1]if common else '',count=common[0][1]if common else 0,**reasons)
