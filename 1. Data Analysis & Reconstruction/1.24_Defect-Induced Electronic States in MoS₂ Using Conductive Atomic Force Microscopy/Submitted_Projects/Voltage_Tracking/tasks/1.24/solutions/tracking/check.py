"""Standard library replay of the exported scores and window effects."""
import csv, gzip, hashlib, math, statistics
from pathlib import Path
assert hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest()==Path('READY').read_text().split()[0]
def read(name):
    with open(name) as f:return list(csv.DictReader(f))

links=read('links.csv')
iv=read('iv.csv')
lookup={(r['channel'],r['track'],r['first']):r for r in iv}
assert len(lookup)==len(iv)
for r in iv:
    accepted=int(r['accepted'])
    for key in ('disk','background','contrast'):
        fields=[r[key+'_'+s] for s in ('a','b','mean','half_range')]
        if not accepted:
            assert not any(fields) and not r['segment']
            continue
        a,b,v,h=map(float,fields)
        assert abs(v-(a+b)/2)<1e-10 and abs(h-abs(a-b)/2)<1e-10
    for s in ('a','b'):
        if accepted:assert abs(float(r['disk_'+s])-float(r['background_'+s])-float(r['contrast_'+s]))<1e-5
assert len(links)==246 and len(set((r['channel'],r['track'],r['first']) for r in links))==246
for r in links:
    q=lookup[r['channel'],r['auto'],r['first']]
    assert r['accepted']==q['accepted']
    for tag in ('assignment','raw','local','auto'):
        if tag=='auto' and not int(r['accepted']):
            assert not r['auto_loss']
            continue
        loss=abs(float(r[tag+'_a'])-float(r[tag+'_b']))
        assert abs(loss-float(r['auto_loss' if tag=='auto' else tag]))<1e-9
        if tag=='auto':
            assert q['contrast_a']==r['auto_a'] and q['contrast_b']==r['auto_b']
    for tag in ('assignment','raw'):
        assert r[tag+'_fallback']==(r['auto_loss'] or r[tag])

def select(row):
    x=row['support']
    for r in links:
        if r['channel']!=row['channel'] or row['track'] not in ('both',r['track']):continue
        if x.startswith('matched') and r['accepted']=='0':continue
        if x.endswith('old_shared') and r['old_shared']=='0':continue
        if 'high' in row and float(row['low'])<=float(r['V'])<=float(row['high']):continue
        yield r

def check(row):
    take=list(select(row))
    assert len(take)==int(row['n']) and sum(int(r['accepted']) for r in take)==int(row['accepted'])
    if 'width' in row:assert round((float(row['high'])-float(row['low']))*10)+1==int(row['width'])
    tag='assignment_fallback' if row['support']=='full_assignment' else 'raw_fallback'
    mae=math.fsum(float(r[tag]) for r in take)/len(take)
    assert abs(mae-float(row['mae']))<1e-10
    for name in ([row['control']] if 'control' in row else ['assignment','raw','local']):
        control=math.fsum(float(r[name]) for r in take)/len(take)
        assert abs(control-float(row['control_mae' if 'control' in row else name]))<1e-10
        assert abs(mae-control-float(row['difference' if 'control' in row else 'delta_'+name]))<1e-10
scores=read('scores.csv')
for r in scores:check(r)
with gzip.open('omissions.csv.gz','rt') as f:
    keys=set()
    for r in csv.DictReader(f):
        check(r)
        key=tuple(r[t] for t in ('channel','support','track','high','low'))
        assert key not in keys
        keys.add(key)
assert len(keys)==23071
print('verified',len(iv),'IV rows',len(links),'links',len(scores),'comparisons',len(keys),'omissions')
for ch in ('trace','return_refit'):
    for k in sorted({r['track'] for r in iv if r['channel']==ch}):
        rows=[r for r in iv if r['channel']==ch and r['track']==k and r['accepted']=='1']
        spans=[[r['V'] for r in rows if r['segment']==j] for j in sorted({r['segment'] for r in rows})]
        print(ch,k,len(rows),[(s[0],s[-1]) for s in spans],'repeat px',statistics.median(float(r['repeat_distance_px']) for r in rows))
