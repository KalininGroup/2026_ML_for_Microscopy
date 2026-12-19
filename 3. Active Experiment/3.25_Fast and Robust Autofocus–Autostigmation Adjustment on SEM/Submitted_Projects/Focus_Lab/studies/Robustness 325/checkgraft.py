from study import *
from paths325 import motion
import pandas as pd
def one(v):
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
            u=p[:c-q-1];assert steps[:len(u)]==u and len(steps)<c
            end=np.sum([(z,x,y)]+u,axis=0)
            stay=int(not end.any());ok=int(r['exact']);base=int(old['exact'])
            final=np.sum([(z,x,y)]+steps,axis=0)
            assert int(not final.any())==ok
            if len(u)<len(steps):
                seq=np.cumsum([(z,x,y)]+u,axis=0)
                table=g[tuple((seq+h).T)][:,0];assert np.array_equal(final,seq[table.argmax()])
                assert sum((abs(end-final)+1)//2)==len(steps)-len(u)
            out=acc.setdefault((k,c,q),np.zeros(9))
            out+=[base,stay,ok,ok and not stay,stay and not ok,ok and not base,base and not ok,len(u)+1,len(steps)+1]
    return [dict(v=v,seed=k,cap=c,reserve=q,**dict(zip(('base','stay','MS','saved','harmed','net_win','net_loss','stay_cost','cost'),a/len(cases(v)))))for (k,c,q),a in acc.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(3)as pool:df=pd.DataFrame([r for part in pool.map(one,VOLS)for r in part])
    assert len(df)==720
    df.to_csv(D/'graft_control.csv',index=False)
    m=df.drop(columns=['seed']).groupby(['cap','reserve']).mean(numeric_only=True)
    m.to_csv(D/'graft_control_summary.csv')
    print(m.round(4))

