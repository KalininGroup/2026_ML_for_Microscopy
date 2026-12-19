"""Second implementation. Consumes saved JSON, uses integer bitmask DP, no SciPy."""
import math
def check(case,y,p):
    def mask(rows):
        return [{i for i,z in enumerate(row) if z is not None} for row in rows]
    def inrange(z,w):
        return sum((a-b)**2 for a,b in zip(z,w))<=16.
    yt,pt=mask(y),mask(p)
    graph=[{} for _ in p[0]]
    pairs=[]
    truth=claims=partial=0
    for t in range(0,len(y),2):
        eligible=yt[t]&yt[t+1]
        proposals=pt[t]|pt[t+1]
        complete=pt[t]&pt[t+1]
        truth+=len(eligible)
        claims+=len(proposals)
        partial+=len(proposals-complete)
        links=set()
        for i in eligible:
            for j in complete:
                if all(inrange(y[f][i],p[f][j]) for f in (t,t+1)):
                    graph[j][i]=1+graph[j].get(i,0)
                    links.add((i,j))
        pairs.append(links)
    best={0:0}
    for edges in graph:
        if not edges: continue
        old=dict(best)
        for mask0,val in old.items():
            for i,h in edges.items():
                flag=1<<i
                if flag&mask0: continue
                new=flag|mask0
                best[new]=max(best.get(new,0),val+h)
    k,m=case['k'],case['mid']
    def ids(i,start,end):
        return {b for row in pairs[start:end] for a,b in row if a==i}
    retained=joined=linked=0
    for i in range(k):
        if case['kind']=='move':
            retained+=bool(ids(i,m-3,m)&ids(i,m,m+3))
        if case['kind']=='replace':
            later={b for row in pairs[m:] for a,b in row if a>=k}
            joined+=bool(ids(i,0,m)&later)
        if case['kind']=='sweeps':
            linked+=bool(ids(i,0,m)&ids(i,m,len(pairs)))
    reacquired=sum(bool(ids(i,s-3,s)&ids(i,e,e+3)) for i,s,e in case['gaps'])
    return dict(hit=max(best.values()),truth=truth,claims=claims,partial=partial,
                retained=retained,joined=joined,linked=linked,reacquired=reacquired)

def validate_all(cases,predictions):
    assert cases.keys()==predictions.keys()
    rows={}
    for key,entry in cases.items():
        rows[key]=check(entry['meta'],entry['truth'],predictions[key])
    return rows

if __name__=='__main__':
    import json,os
    from pathlib import Path
    labels=Path(__file__).resolve().parent/'hidden'/'labels.json'
    rows=validate_all(json.loads(labels.read_text()),json.loads(Path('output.json').read_text()))
    h=sum(r['hit'] for r in rows.values())
    d=sum(r['claims']+r['truth'] for r in rows.values())
    Path(os.environ.get('HILLCLIMB_RESULT','result.json')).write_text(json.dumps({'score':2*h/d}))
    print(f'Independent pair F1 {2*h/d:.12f}, {h} matches, denominator {d}')
