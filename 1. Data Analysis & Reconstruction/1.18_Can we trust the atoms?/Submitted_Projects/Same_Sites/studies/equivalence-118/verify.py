"""Offline check of the equivalence run. No data, NumPy only. Usage: python -E -B verify.py"""
import json,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;H=lambda n:hashlib.sha256((here/n).read_bytes()).hexdigest()
L=json.loads((here/'protocol.lock.json').read_text())
for n,h in L['sha256'].items():assert H(n)==h,n+' changed after the lock'
O=json.loads((here/'outputs.sha256.json').read_text())
for n,h in O.items():assert H(n)==h,n+' changed after the run'
R=json.loads((here/'results.json').read_text())
for name,v in R.items():
    rows=v['rows'];use=[r for r in rows if r['identical'] is not None];same=sum(r['identical'] for r in use);t=np.array([r['t_eq'] for r in rows])
    assert len(rows)==v['frames'] and len(use)==v['usable'] and same==v['identical'] and v['holds']==(len(use)>0 and same/len(use)>=.99)
    assert all((r['identical'] is None)==(not 0<=r['t_eq']<=1) for r in rows) and all(r['max_abs_diff_px']<1e-9 for r in use if r['identical'])
    assert abs(np.median(t)-v['t_eq']['median'])<1e-12 and v['sites_shipped']==sum(r['sites_shipped'] for r in rows) and v['sites_first']==sum(r['sites_first'] for r in rows)
    print('%s: %d of %d usable frames identical, holds %s, median equivalent cutoff %.3f, sites %d shipped and %d filtering first'%(name,same,len(use),v['holds'],np.median(t),v['sites_shipped'],v['sites_first']))
print('lock and output hashes match; the summary follows from the per-frame rows')
