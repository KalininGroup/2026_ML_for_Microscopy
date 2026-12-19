"""Independent, scalar verification of the two-bracket result. Retrospective known-handedness sensitivity."""
from pathlib import Path
import math,json,cmath,statistics as st
from collections import defaultdict
root=Path(__file__).parent
records=json.loads((root/'eligible.json').read_text())
ref=json.loads((root/'two.json').read_text(encoding='utf-8-sig'))
def phase(a):
    z=complex(*a)
    return z/abs(z)
# A transformation acts as z -> phase * z or phase * conjugate(z).
pairs=[(phase(r['pair']),phase(r['target']))for r in records]
names=[r['series']for r in records]
lens=[abs(complex(*r['target']))for r in records]
def params(i):
    x,y=pairs[i]
    return (y*x.conjugate(),y*x)
def pick(a):
    u,v=a
    return 0 if abs(u)>abs(v) else 1
def value(par,k,held):
    return (par[k].conjugate()*held[k]).real/abs(par[k])
def stats():
    moments={s:[sum(params(i)[k]for i,t in enumerate(names)if t==s)/names.count(s)for k in (0,1)]for s in sorted(set(names))}
    summary={}
    for s,target in moments.items():
        training=[i for i in range(len(names))if names[i]!=s]
        fixed=pick([sum(v[k]for t,v in moments.items()if t!=s) for k in (0,1)])
        anchors=defaultdict(list)
        for i in training:
            candidate=[j for j in training if names[j]!=names[i]]
            dot={j:abs((pairs[i][1].conjugate()*pairs[j][1]).real)for j in candidate}
            for j in candidate:
                if dot[j]>.25:continue
                tight=[k for k in candidate if dot[k]>math.sqrt(3)/2 and max(lens[j]/lens[k],lens[k]/lens[j])<=1.25]
                if not tight:continue
                k=min(tight,key=lambda v:abs(math.log(lens[j]/lens[v])))
                def outcome(index):
                    a=[b+c for b,c in zip(params(i),params(index))]
                    return value(a,pick(a),target),value(a,fixed,target)
                u,v=outcome(j);w,z=outcome(k)
                anchors[i].append([u,w,v,z])
        row=[st.fmean(st.fmean(a[k]for a in val) for val in anchors.values())for k in range(4)]
        for col,actual in zip(['spread','tight'],row[:2]):
            assert math.isclose(actual,ref['primary']['series'][s][col],abs_tol=1e-10)
        summary[s]=dict(spread=row[0],tight=row[1],fixed_spread=row[2],fixed_tight=row[3],
            fixed_difference=row[2]-row[3],reference_is_rotation=fixed==0)
    return dict(mean={k:st.fmean(row[k]for row in summary.values())for k in next(iter(summary.values()))},series=summary)
if __name__=='__main__':print(json.dumps(stats(),indent=2))

