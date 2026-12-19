"""Read-only, standard-library checks of the local replay evidence."""
import csv,hashlib,json,statistics,math,sys
from pathlib import Path
assert __debug__
p=Path(__file__).resolve().parent
def obj(name):return json.loads((p/name).read_text(encoding="utf-8"))
def rows(name):
    with (p/name).open(encoding="utf-8",newline="")as f:return list(csv.DictReader(f))
def sha(name):return hashlib.sha256((p/name).read_bytes()).hexdigest()
v=obj('verified.json')
for name,h in v['hashes'].items():assert sha(name)==h,name
assert sha('Protocol.md')==obj('fits.json')['protocol']
f=obj('fits.json')['fits'];m=obj('check.json')
assert not f['original']['success'] and f['full']['success'] and f['full']['common_max_grad']<1e-6
assert f['full']['derivative']['max_disagreement']<1e-6
t=rows('original-trace.csv')
assert float(t[-1]['loss'])==f['original']['reported_loss'] and float(t[16]['loss'])==f['original']['loss']
line=rows('line.csv')
assert all(float(r['mixed_change'])>0>float(r['double_change']) for r in line[1:])
assert m['original']==m['refit'] and m['refit']['trigger']
assert math.isclose(statistics.mean(m['original']['dates'].values()),-.5023092230089314)
assert math.isclose(m['excluded']['date_delta'],-.4963228284511083)
cases=rows('actions.csv')
assert len(cases)==1250
changed=[(r['fit'],r['index'],r['draw']) for r in cases if r['move_changed']=='1']
assert changed==[(name,'36','1')for name in ('rounded','full','restart')]
full=[r for r in cases if r['fit']=='full']
assert len(full)==250 and max(int(r['max_intensity_diff'])for r in full)==1
for d in range(5):
    group=[r for r in full if int(r['draw'])==d]
    assert len(group)==50
    delta=sum(int(r['error'])-int(r['original_error'])for r in group)/(50*49)
    s={r['fit']:r for r in rows('draws.csv')if int(r['draw'])==d}
    assert math.isclose(float(s['full']['date_delta'])-float(s['original']['date_delta']),delta,abs_tol=1e-14)
traces=rows('native.csv')
native={(r['fit'],int(r['index']),int(r['draw']),r['arm']):r for r in traces}
assert len(native)==len(traces)==1000
for arm in ('multiH','hybrid'):
    flips=[]
    for i in range(50):
        for d in range(5):
            a,b=(native[n,i,d,arm]for n in ('original','full'))
            if a['first']!=b['first'] or a['hit']!=b['hit']:flips.append((i,d,a['hit'],b['hit']))
    assert flips==[(36,1,'1','0')],flips
print('Verified',len(v['hashes']),'files, 250 matched pairs and 1,000 simulator runs. One changed action on repeat 1, index 36.')
