from study import *
from angular import anis
from scipy.stats import spearmanr
from collections import Counter
import pandas as pd
def geometry(v):
    a=read(v)[2:-2,2:-2,2:-2];h=len(a)//2
    pts=cases(v);origin=(0,0,0)
    assert len(pts)==len(a)**3
    coords=dict(zip(pts,[tuple(x+h for x in p)for p in pts]))
    def side(p,r):
        for k in range(3):
            for d in (-r,r):
                q=tuple(x+int(j==k)*d for j,x in enumerate(p))
                if q in coords:yield q
    def climb(s,k):
        distance={origin:0};front=[origin]
        for p in front:
            for d in range(1,k+1):
                for q in side(p,d):
                    if q not in distance and s[q]<s[p]:
                        distance[q]=distance[p]+1;front.append(q)
        return distance
    rows=[];peaks=[]
    for name,i in [('weak',17),('total',0),('fft',18)]:
        s={p:float(a[q][i])for p,q in coords.items()}
        one=climb(s,1);two=climb(s,2)
        assert set(one)<=set(two)
        for p in pts:
            neigh=list(side(p,1))
            strict=all(s[q]<s[p] for q in neigh)
            internal=len(neigh)==6
            if strict and p!=origin:
                assert p not in one
                peaks.append(dict(v=v,score=name,z=p[0],x=p[1],y=p[2],interior=int(internal),above=int(s[p]>s[origin]),reachable2=int(p in two),
                             improves2=int(any(s[q]>s[p] for q in side(p,2))),off_focus=int(p[0]!=0)))
        interior=[p for p in peaks if p['score']==name and p['interior']]
        rows.append(dict(v=v,date=DATES[v],score=name,n=len(s),one=len(one)/len(s),two=len(two)/len(s),one25=sum(i<25 for i in one.values())/len(s),
                    two25=sum(i<25 for i in two.values())/len(s),one20=sum(i<20 for i in one.values())/len(s),
                    stronger=sum(q>s[origin]for q in s.values()),interior=len(interior),off=sum(q['off_focus']for q in interior),
                    off_rate=sum(q['off_focus']for q in interior)/(len(a)-2)**3,anis=float(np.linalg.norm(anis(a[h,h,h])))))
    dist={p:{}for p in pts}
    for i,name in ((17,'weak'),(0,'total')):
        s={p:a[q][i] for p,q in coords.items()};d=climb(s,1);e=climb(s,2)
        for p in pts:dist[p].update({name+'1':d.get(p,-1),name+'2':e.get(p,-1)})
    return rows,peaks,[dict(v=v,z=p[0],x=p[1],y=p[2],**r)for p,r in dist.items()]
if __name__=='__main__':
    data=[geometry(v) for v in VOLS]
    for i,n in enumerate(('geometry','peaks','reachable')):
        save(n+'.csv',[r for d in data for r in d[i]])
    df=pd.read_csv(D/'geometry.csv')
    print(df.groupby('score')[['one','two','one25','two25','one20','off_rate']].mean())
    for n,g in df.groupby('score'):
        print(n,g.interior.sum(),g.off.sum(),sum(g.interior>0),spearmanr(g.anis,g.off_rate).statistic)

