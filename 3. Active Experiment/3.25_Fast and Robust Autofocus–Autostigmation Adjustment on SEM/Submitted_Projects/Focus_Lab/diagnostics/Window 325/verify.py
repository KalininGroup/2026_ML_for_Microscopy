"""Additional independent endpoint and path checks on the archived study. No raw images required."""
from pathlib import Path
import numpy as np,sys,json,hashlib,ast,csv,statistics
from fractions import Fraction
from collections import defaultdict
root=Path(__file__).resolve().parent
result=root/'results'
assert __debug__
def rows(f):
    with (result/f).open(newline='',encoding='utf-8-sig')as fd:return list(csv.DictReader(fd))
def parsed(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
locked=parsed(root/'lock.json')
assert sha(root/'lock.json')==parsed(result/'runs.json')['lock']
for name,h in locked['files'].items():assert sha(root/name)==h
checks=rows('raw_paths.csv')
assert len(checks)==6720==len({tuple(r[x] for x in ('v','kind','window','side','arm'))for r in checks})
by=defaultdict(list)
for r in checks:by[r['v'],r['kind']].append(r)
assert len(by)==80
est=defaultdict(list)
for (v,k),records in sorted(by.items()):
    h=locked['half'][v];d=locked['dates'][v]
    with np.load(result/(v+'-'+k+'.npz'),allow_pickle=False)as data:
        loc=data['locations'].astype(int);arms=data['arms'].tolist();receipts=data['results']
    for spec in records:
        i=int(spec['index']);side=int(spec['side'])
        c=loc[i,:3];start=loc[i,3:]
        assert tuple(start)==ast.literal_eval(spec['physical_start'])
        if k=='wall':
            lo=np.full(3,-h);hi=-lo
            if side:lo[c>0]=-1;hi[c<0]=1
        else:
            lo=side*c-h+1;hi=side*c+h-1
        row=receipts[side,arms.index(spec['arm']),i].astype(int)
        assert tuple(row)==ast.literal_eval(spec['result'])
        path=np.array(json.loads(spec['path_relative_to_start']))+start
        assert np.array_equal(path[0],start) and np.array_equal(path[-1],row[:3])
        assert len(path)==row[3]==row[4] and np.abs(np.diff(path,axis=0)).sum()==row[5]
        out=np.any((path<lo)|(path>hi),axis=1)
        assert not out[:-1].any() and out[-1]==(row[-1]==2)
        assert len(set(map(tuple,path[~out])))==row[6]
    for side in range(2):
        for name in ('learn','tuned','safeH','safeTuned','swap'):
            a=receipts[side,arms.index(name)]
            exact=sum(1 for z,x,y,_,_,_,_,reason in a.tolist() if z==x==y==0 and reason in (0,1))
            est[k,side,name,d].append(Fraction(exact*100,len(a)))
assessment=parsed(result/'assessment.json')
for k in ('wall','translated'):
    dates=sorted(set(locked['dates'].values()))
    def contrast(x,y,side=1):
        return [statistics.mean(est[k,side,x,d])-statistics.mean(est[k,side,y,d])for d in dates]
    gain=contrast('learn','tuned')
    donor=statistics.mean(contrast('learn','swap'))
    passed=statistics.mean(gain)>=5 and sum(z>0 for z in gain)>=6 and all(sum(gain)-z>0 for z in gain)and donor>=5
    assert passed==assessment[k]['supports_corrections']
    for key,vals in [('mean_pp',gain),('bounded_gain_pp',contrast('safeH','safeTuned')),('reference_pp',contrast('learn','tuned',0))]:
        assert abs(float(statistics.mean(vals))-assessment[k][key])<1e-10
    print(k,'exact-stop gain (pp)',float(statistics.mean(gain)),'passed',passed)
print('All',len(checks),'raw paths match the saved endpoints, charges, travel and limits.')

