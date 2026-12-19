"""Offline check: lock and output hashes, then every table, interval and verdict of results.json rebuilt from the saved rows. NumPy and SciPy, no GPU.
The 10,000 resamples take a few minutes. Usage: python -E -B verify.py"""
import json,hashlib,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in('protocol.lock.json','outputs.sha256.json'):
    L=json.loads((here/f).read_text());L=L.get('files',L)
    for n,h in L.items():assert H(here/n)==h,n
print('protocol, weights and output hashes match')
s=importlib.util.spec_from_file_location('ensemble118_analyze',here/'analyze.py');A=importlib.util.module_from_spec(s);s.loader.exec_module(A)
src=json.loads((here/'rows.json').read_text());R=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'ranking-118'/'rows.json').read_text())
for c in src:
    assert all(a['state']==b['state'] and a.get('i')==b.get('i') and a.get('j')==b.get('j') for a,b in zip(old[c]['rows'],src[c]['rows'])) and len(old[c]['rows'])==len(src[c]['rows'])
print('the scored spacings are those of ranking-118, row for row')
def same(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:same(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for k,(x,y) in enumerate(zip(a,b)):same(x,y,path+'/'+str(k))
    elif isinstance(a,float) or isinstance(b,float):assert (a!=a and b!=b) or abs(a-b)<=1e-7,(path,a,b)
    else:assert a==b,(path,a,b)
for c in src:same(json.loads(json.dumps(A.cohort(src[c],c=='zhang'))),R[c],c)
z=R['zhang'];e=z['all']['ci']['primary_minus']['evidence'];d=z['sites']['ensemble_minus_starter'];ci=z['sites']['ci'];v=R['verdict']
assert v['beats_evidence']==bool(e['relative']<=-.05 and e['ci'][1]<0)
assert v['detector_beats_starter']==bool(d['pairs_points']>=3. and ci['pairs_points'][0]>0 and ci['spacing_error_px'][1]<=0 and ci['spurious'][1]<=0)
print('reliability: combined minus evidence %+.4f px [%+.4f, %+.4f], %.1f%% -> beats evidence: %s'%(e['diff'],e['ci'][0],e['ci'][1],100*e['relative'],v['beats_evidence']))
print('detector: %+.1f points of lattice spacings [%+.1f, %+.1f], spacing error %+.3f px, spurious %+d -> beats starter: %s'%(d['pairs_points'],ci['pairs_points'][0],ci['pairs_points'][1],d['spacing_error_px'],d['spurious'],v['detector_beats_starter']))
