"""Independent, standard-library audit of every primary and classical comparison at 25."""
import gzip,csv,hashlib,json,math,sys
from pathlib import Path
from statistics import mean
if not __debug__:raise SystemExit("Run with assertions enabled")
root=Path(__file__).resolve().parent
def read(p):
    with (root/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
protocol=json.loads((root/'protocol.lock.json').read_text())
for name,h in protocol['inputs'].items():
    if name.startswith('upstream/'):
        f=root.parent/'benchmark/screen/evidence'/name
        if not f.exists():raise FileNotFoundError(f)
        if sha(f)!=h:
            # Git exports may have normalized CRLF in the upstream snapshot.
            b=f.read_bytes().replace(b'\r\n',b'\n')
            assert any(hashlib.sha256(a).hexdigest()==h for a in [b,b.replace(b'\n',b'\r\n')]),name
    elif name!='volumes.csv' and not name.startswith('vol_'):
        assert sha(root/name)==h,name
assert sha(root/'starts.csv')==json.loads((root/'preflight.json').read_text())['inventory']['starts_sha256']
starts={}
for r in read('starts.csv'):
    starts.setdefault(r['volume'],set()).add(tuple(int(r[c]) for c in ('z','x','y')))
assert len(starts)==40 and sum(map(len,starts.values()))==25346
all_rows=read('reports/volumes.csv')
out={(r['volume'],r['arm']):r for r in all_rows if r['cap']=='25' and r['group']=='all'}
arms=['learned','lmin_quad','quadratic','date','scalar','learned_axis','once']
total=0
for vol,per in starts.items():
    h=max(p[0] for p in per)
    hits={a:{} for a in arms}
    with gzip.open(root/'runs'/(vol+'.csv.gz'),'rt') as f:
        for r in csv.DictReader(f):
            total+=1
            if r['cap']!='25' or r['arm'] not in hits:continue
            arm=r['arm']
            p=tuple(int(r[c]) for c in ('z','x','y'))
            assert p in per and p not in hits[arm]
            z,x,y=p
            seq=bytes.fromhex(r['path'])
            assert int(r['requests'])==1+len(seq)<=25
            radius=0
            synth=0
            for b in seq:
                assert radius<=h+2 and 0<=b<125 and b!=62
                z+=b//25-2;x+=(b//5)%5-2;y+=b%5-2
                radius=max(abs(z),abs(x),abs(y))
                synth+=int(h<radius<=h+2)
            assert int(r['synthetic'])==synth
            assert int(r['final_error'])==abs(z)+abs(x)+abs(y)
            ok=(z,x,y)==(0,0,0)
            assert r['outcome']==('success' if ok else 'left_area' if radius>h+2 else 'wrong_stop')
            hits[arm][p]=(ok,ok and not synth,len(seq)+1)
    for arm,values in hits.items():
        assert values.keys()==per
        for key,x in zip(['exact','strict','requests'],zip(*values.values())):
            assert math.isclose(mean(x),float(out[vol,arm][key]),abs_tol=1e-10)
assert total==json.loads((root/'reports/decision.json').read_text())['n_runs']==1064532
for a in arms:
    print(a,round(100*mean(float(out[v,a]['exact']) for v in starts),4))
print('Passed. Recounted',total,'episodes. Replayed endpoints and cost for',25346*len(arms),'traces.')

