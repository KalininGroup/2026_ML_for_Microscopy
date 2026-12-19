"""Known-truth replay. Dynamic programming over subsets of truth columns."""
import math,statistics
def score_case(r):
    pred=r['yx']
    x=r['truth']
    v=r['valid']
    t=r['present']
    n=len(x)
    assert n==len(pred)==len(t)==len(v)
    k=len(x[0])
    m=len(pred[0])
    assert all(len(p)==m==len(q) and len(h)==k==len(g) for p,q,h,g in zip(pred,v,x,t))
    d={(i,j):[math.dist(p[i],q[j]) for p,q,a,b in zip(pred,x,v,t) if a[i] and b[j]]
       for i in range(m) for j in range(k)}
    best={0:(0,[])}
    for i in range(m):
        nxt=best.copy()
        for mask,(count,links) in best.items():
            for j in range(k):
                if mask>>j&1: continue
                new=mask|(1<<j)
                c=count+sum(e<=4 for e in d[i,j])
                if c>nxt.get(new,(0,))[0]:
                    nxt[new]=(c,links+[(i,j)])
        best=nxt
    tp,links=max(best.values(),key=lambda row:row[0])
    errors=[e for ij in links for e in d[ij]]
    fp=sum(map(sum,v))-tp
    fn=sum(map(sum,t))-tp
    return dict(loss=fp+fn,tp=tp,fp=fp,fn=fn,expected=k,proposed=m,
                median_px=round(statistics.median(errors),4) if errors else None,
                matches=links)
if __name__=='__main__':
    import sys,json
    for path in sys.argv[1:]:
        data=json.load(open(path))
        rows={key:score_case(r) for key,r in data['cases'].items()}
        for name,row in rows.items(): print(name,row)
        print(path,{k:sum(r[k] for r in rows.values()) for k in ('loss','tp','fp','fn','expected','proposed')})
