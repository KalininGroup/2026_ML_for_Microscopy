"""Independent counts and charge checks from path strings, no model imports."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,gzip,csv
D=Path(__file__).parent
lock=json.loads((D/'lock.json').read_text())
for name,digest in lock['digests'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
for prefix in ('conversion','gain'):
    stored=[row['Hash'].lower()for row in json.loads((D/(prefix+'.lock')).read_text(encoding='utf-8-sig'))]
    assert sorted(stored)==sorted(hashlib.sha256((D/(prefix+'.'+ext)).read_bytes()).hexdigest()for ext in ('md','py'))
def decode(r,name):
    seq=[r['start']]
    travel=0
    for v in bytes.fromhex(r['path']):
        delta=[v//25-2,v//5%5-2,v%5-2]
        assert sum(d!=0 for d in delta)==1 and max(map(abs,delta))<=2
        seq.append([x+y for x,y in zip(seq[-1],delta)])
        travel+=sum(map(abs,delta))
    assert seq[0]==lock['starts'][r['j']] and seq[-1]==r['end']
    assert travel==r['travel'] and len(seq)==r['requests']
    wide=name in ('switch','switch_plain','digital','sham')
    assert len(seq)+2*wide==r['total']<=25
    assert r['exact']==int(not any(seq[-1]))
    return dict(name=name,field=r['field'],j=r['j'],exact=r['exact'],visited=int([0,0,0] in seq),total=r['total'],travel=travel,err=sum(map(abs,seq[-1])))
def audit():
    paths=[];max_shift=0
    for p in (D/'records').glob('*.jsonl'):
        records=[json.loads(line)for line in p.read_text().splitlines()]
        prior={(r['j'],r['name']):r for r in records}
        for r in records:
            paths.append(decode(r,r['name']))
            if r['name']=='low_veto':assert prior[r['j'],'low']['path'].startswith(r['path'])
        with gzip.open(p.with_suffix('.csv.gz'),'rt')as f:
            obs=pd.read_csv(f)
            assert not obs.duplicated(['j','i','mag','z','x','y']).any()
            assert np.all(obs.seed==18000000+records[0]['idx']*10000+obs.j*100+obs.i)
            max_shift=max(max_shift,abs(obs.wd_um-obs[obs.mag==250000].wd_um.median()).max())
    for p in (D/'gain').glob('*.json'):
        for r in json.loads(p.read_text()):paths.append(decode(r,'half'))
    d=pd.DataFrame(paths).sort_values(['field','j','name'])
    val=pd.read_csv(D/'verified.csv');gain=pd.read_csv(D/'gain_verified.csv').assign(name='half')
    q=pd.concat([val,gain]).sort_values(['field','j','name'])
    assert len(q)==len(d)==1408
    for k in d:assert d[k].tolist()==q[k].tolist(),k
    print('All paths correct. Largest reference shift, micrometres',max_shift)
    t=d.pivot(index=['field','j'],columns='name',values='exact')
    print(t.groupby(level=0).sum().to_string())
    print(d.groupby('name')[['exact','visited','total','travel','err']].agg({'exact':'sum','visited':'sum','total':'mean','travel':'mean','err':'mean'}).round(3).to_string())
    results=[]
    for arm in ['switch','half','low_veto']:
        for b in t.columns:
            diff=t[arm]-t[b];g=diff.groupby(level=0).mean()
            results.append(dict(candidate=arm,control=b,wins=int((diff>0).sum()),losses=int((diff<0).sum()),net=diff.mean(),positive=int((g>0).sum()),minimum=min(g.drop(i).mean()for i in g.index)))
    a=pd.DataFrame(results)
    a.to_csv(D/'audit_pairs.csv',index=False)
    print(a[(a.candidate=='half')|((a.candidate=='low_veto')&(a.control=='low'))].round(4).to_string(index=False))
if __name__=='__main__':audit()

