"""Independent arithmetic and indexing audit, standard library only."""
import csv,math,json,statistics,zipfile,base64
from pathlib import Path
def read(name):return list(csv.DictReader(open(name)))
def close(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-7),(x,y)
def keys(rows):
    assert [(int(r['first']),int(r['track'])) for r in rows]==[(n,t) for n in range(24,106,2) for t in (0,1)]
    for i,r in enumerate(rows): close(r['V'],(20-i//2)/10)
links=read('links.csv');iv=read('iv.csv');ret=read('return_links.csv')
for arr in links,iv,ret:keys(arr)
for a,b,c in zip(links,iv,ret):
    assert a['usable']==b['usable']==c['usable'] and a['same']==c['same']
    assert bool(int(a['same']))==all(int(a[k]) for k in ('local','assignment','native'))
    assert bool(int(b['usable']))==bool(not b['reason'])
    for suffix in 'ab':
        close(b['contrast_'+suffix],a['trace_fusion_'+suffix])
    for key in ('contrast','current','background'):
        x,y=[float(b[key+'_'+s]) for s in 'ab']
        close((x+y)/2,b[key+'_mean']);close(abs(x-y)/2,b[key+'_half_range'])
def select(rows,r):
    return [l for l in rows if int(l[r['mask']]) and r['track'] in ('both',l['track'])]
for r in read('scores.csv'):
    col=r['channel']+'_'+r['method']
    sel=select(links,r)
    assert len(sel)==int(r['n'])
    close(statistics.mean(abs(float(a[col+'_a'])-float(a[col+'_b'])) for a in sel),r['mae'])
for r in read('return_scores.csv'):
    sel=select(ret,r)
    k=r['method']
    close(statistics.mean(abs(float(a[k+'_delta0'])-float(a[k+'_delta1'])) for a in sel),r['mae'])
for name,rows in [('omissions.csv',links),('return_omissions.csv',ret)]:
    data=read(name)
    for r in data:
        prefix=r['channel']+'_' if 'channel' in r else ''
        sel=[a for a in select(rows,r) if not float(r['low'])<=float(a['V'])<=float(r['high'])]
        assert len(sel)==int(r['remaining'])
        k=prefix+r.get('control',r['method'])
        close(statistics.mean(float(a[prefix+'fusion'])-float(a[k]) for a in sel),r['delta'])
    print(name,len(data),'effects reproduced')
assert sum(int(l['usable']) for l in links)==44
assert sum(int(l['same']) for l in links)==33
for f in ['maps.npz','motion.npz','return_motion.npz']:
    with zipfile.ZipFile(f) as z:assert z.testzip() is None
frames=json.loads(Path('frames.json').read_text())
assert len(frames)==41 and sum(len(f['images']) for f in frames)==82
assert all(base64.b64decode(s).startswith(b'\x89PNG') for f in frames for s in f['images'])
print('All link, map and summary checks passed.')
