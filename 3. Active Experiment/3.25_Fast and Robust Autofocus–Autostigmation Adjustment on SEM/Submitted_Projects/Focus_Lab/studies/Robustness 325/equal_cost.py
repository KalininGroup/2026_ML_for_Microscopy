"""Supplementary. Integrate exactly over all distinct previously seen settings of equal return cost."""
from study import *
from finish_policy import finish
from paths325 import motion
import pandas as pd
def job(v):
    ref={}
    with gzip.open(L/'paths'/f'{v}.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            if r['arm']=='ppo'and r['cap']in ('20','25'):ref[tuple(int(r[c])for c in ('seed','cap','z','x','y'))]=r
    g=read(v);h=len(g)//2
    acc={}
    with gzip.open(D/'graft'/(v+'.csv.gz'),'rt')as f:
        for r in csv.DictReader(f):
            if r['score']!='0':continue
            k,c,z,x,y=key=tuple(int(r[j])for j in ('seed','cap','z','x','y'))
            old=ref[key];q=int(r['reserve']);p=decode(old['path']);steps=decode(r['path'])
            u=p[:c-q-1];start=(z,x,y)
            pos=[0,0,0];seen={};hist=[];ex=False
            for i in range(len(u)+1):
                if i:pos=[j+d for j,d in zip(pos,u[i-1])]
                at=tuple(j+b for j,b in zip(pos,start))
                if max(map(abs,at))>h:ex=True;break
                seen[tuple(pos)]=at
                hist.append((tuple(pos),g[tuple(t+h for t in at)][0]))
            moves=[]if ex or len(u)+1<c-q else finish(hist,q)
            assert u+moves==steps
            ok,left,ext,d,rev,hit,post=motion(start,steps,h-2)
            assert ok==int(r['exact']) and int(ok and not ext)==int(r['strict'])
            if moves:
                choices=[a for point,a in seen.items() if sum((abs(j-t)+1)//2 for j,t in zip(point,pos))==len(moves)]
                assert choices
                random=choices.count((0,0,0))/len(choices)
            else:random=ok
            base=int(old['exact'])
            out=acc.setdefault((k,c,q),np.zeros(13))
            out+=[base,ok,int(old['strict']),ok and not ext,random,len(moves)>0,len(steps)+1,int(old['requests']),int(ok and not base),int(base and not ok),left,hit>0,ext>0]
    return [dict(v=v,date=DATES[v],seed=k,cap=c,reserve=q,**dict(zip(('base','MS','base_strict','MS_strict','equal_cost','moved','cost','base_cost','wins','losses','exit','visited','margin'),a/len(cases(v)))))for (k,c,q),a in acc.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:df=pd.DataFrame([r for part in pool.map(job,VOLS)for r in part])
    assert len(df)==720
    df.to_csv(D/'equal_cost.csv',index=False)
    m=df.groupby(['v','cap','reserve']).mean(numeric_only=True)
    m['gain']=m.MS-m.base;m['strict_gain']=m.MS_strict-m.base_strict;m['vs_random']=m.MS-m.equal_cost
    a=m.groupby(['cap','reserve']).mean().drop(columns='seed')
    for k in ('gain','strict_gain','vs_random'):
        a[k+'_positive']=m[k].gt(0).groupby(['cap','reserve']).sum()
        a[k+'_min']=m[k].groupby(['cap','reserve']).min()
    a.to_csv(D/'equal_summary.csv')
    print(a[['MS','base_strict','MS_strict','equal_cost','gain_positive','strict_gain_positive','vs_random_positive','gain_min']].round(5).to_string())

