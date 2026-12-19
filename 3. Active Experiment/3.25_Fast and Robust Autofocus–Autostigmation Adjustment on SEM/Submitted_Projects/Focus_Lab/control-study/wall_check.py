"""Count paired trials and retrace every physical step with no model or external dependencies."""
from pathlib import Path
import csv,gzip,json,collections,statistics,sys
home=Path(__file__).parent.resolve()
def emit(file,records):
    with file.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n');w.writeheader();w.writerows(records)
def main(root):
    by=collections.defaultdict(list)
    starts=collections.defaultdict(set)
    for f in sorted(root.glob('*.jsonl.gz')):
        with gzip.open(f,'rt')as data:
            for l in data:
                r=json.loads(l)
                v,j,s,d,m=[r[x]for x in ['volume_id','axis','side','distance','method']]
                p=list(r['start_offset'])
                assert p[j]*s<=0 and r['steps']==len(r['path'])+1<=50
                starts[v,j,s,d,m].add(tuple(p))
                for pred,act,delta,forced in r['path']:
                    a=(act-1)//4
                    target=p[a]+(-2,-1,1,2)[(act-1)%4]
                    if a==j and s*target>d:target=s*d
                    actual=max(-4,min(4,target))
                    assert all(delta[k]==(actual-p[k] if k==a else 0)for k in range(3))
                    p[a]=actual
                assert p==r['final_offset']
                assert r['outcome']==('truncated' if r['outcome']=='truncated' and r['steps']==50 else 'success' if p==[0,0,0] else 'wrong_stop')
                for face in ['all','ZXY'[j]+('+' if s>0 else '-')]:
                    by[v,face,d,m].append(r)
    assert len(starts)==8*6*4*3
    for (v,j,s,d,m),ids in starts.items():
        assert ids==starts[v,j,s,0,'actor'] and len(ids)==len(by[v,'ZXY'[j]+('+' if s>0 else '-'),d,m])
    out=[]
    for (v,face,d,m),rows in sorted(by.items()):
        n=len(rows)
        rates={k:sum(r['outcome']==k for r in rows)/n for k in ['success','wrong_stop','truncated']}
        out.append(dict(volume=v,face=face,d=d,method=m,n=n,**rates,images=statistics.mean(r['steps']for r in rows)))
    emit(root/'fields.csv',out)
    overall=[]
    for d in (0,1,2,4):
        for m in ['actor','reverse','placebo']:
            z=[r for r in out if r['face']=='all' and r['d']==d and r['method']==m]
            scores={k:statistics.mean(r[k]for r in z)for k in ('success','wrong_stop','truncated','images')}
            overall.append(dict(distance=d,method=m,n=sum(r['n']for r in z),**scores))
            print(d,m,overall[-1]['n'],*[round(q,4)for q in scores.values()])
    emit(root/'summary.csv',overall)
    x={(r['volume'],r['d'],r['method']):r['success']for r in out if r['face']=='all'}
    volumes=sorted(set(k[0]for k in x))
    g=lambda v,d:x[v,d,'reverse']-x[v,d,'actor']
    print('Larger gains at 4 than at 0 in',sum(g(v,4)>g(v,0)for v in volumes),'of',len(volumes))
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else home/'wall-results')
