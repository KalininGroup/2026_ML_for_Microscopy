"""Offline integrity and benchmark arithmetic verification; no external dependencies."""
import hashlib,json
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
m=json.loads((root/'SOURCE_MANIFEST.json').read_bytes())
for item in m['files']:
    data=(root/item['path']).read_bytes()
    if hashlib.sha256(data).hexdigest()!=item['sha256'] or hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=item['git_blob']:
        raise SystemExit('Source mismatch: '+item['path'])
    compile(data,item['path'],'exec')
raw=(root/'HELDOUT_RESULTS.json').read_bytes()
if hashlib.sha256(raw).hexdigest()!=m['results_sha256']: raise SystemExit('Results mismatch')
d=json.loads(raw);r=d['runs'];s=d['summary']
if len(r)!=5 or len(m['files'])!=16 or d['release_commit']!=m['release_commit']: raise SystemExit('Manifest mismatch')
for key,field in [('mean_score','score'),('mean_accuracy','accuracy'),('mean_interval','interval')]:
    if abs(s[key]-mean(x[field] for x in r))>1e-10: raise SystemExit('Arithmetic mismatch')
if sum(x['acquisitions'] for x in r)!=730 or any(x['acquisitions']!=146 or x['budget']!=3000 for x in r): raise SystemExit('Acquisition mismatch')
print('PASS: 16 source hashes and syntax; five benchmark records; arithmetic; 146/3000 = 4.8667%')
print('No simulator connection, scoring or acquisitions performed.')
