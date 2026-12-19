"""Verify the frozen baseline from the repository root without editing tracked files."""
from pathlib import Path
import csv, gzip, hashlib, json, shutil, subprocess, sys, tempfile
if not __debug__:
    raise SystemExit("Run without -O so scientific assertions stay on.")
root=Path(__file__).resolve().parent
src=root/'benchmark'
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
combo=(src/'Inspect.html').exists()
with tempfile.TemporaryDirectory(prefix='mlm3-') as tmp:
    staged=Path(tmp)/'benchmark'
    shutil.copytree(src,staged)
    assert not combo
    if not combo:
        results=rows(staged/'Paired outcomes.csv')
        for mode in ('open','clamp'):
            for baseline in ('actor','retry'):
                r=[x for x in results if x['condition']==mode and x['compared_to']==baseline]
                assert len(r)==len({(x['volume_id'],x['start_iz'],x['start_ix'],x['start_iy'])for x in r})==512
                left=sum(x['baseline_result']=='success'for x in r)
                right=sum(x['reversal_result']=='success'for x in r)
                assert left==(350 if mode=='clamp'and baseline=='actor'else 429)
                assert right==(434 if mode=='clamp'else 429)
                if mode=='open':assert all(x['baseline_result']==x['reversal_result']for x in r)
                if mode=='clamp':
                    from collections import Counter
                    changed=[v for v in r if v['baseline_result']!=v['reversal_result']]
                    actual=Counter((v['baseline_result'],v['reversal_result'])for v in changed)
                    if baseline=='actor':
                        assert actual=={('truncated','success'):84,('truncated','wrong_stop'):5}
                    else:
                        assert actual=={('truncated','success'):2,('wrong_stop','success'):3}
                        assert set(v['volume_id'] for v in changed)=={'vol_17','vol_19','vol_24'}
                    def face(v):return max(abs(int(v[k])) for k in ('start_iz','start_ix','start_iy'))==4
                    assert sum(face(v)for v in r)==264
                    assert sum(face(v) and v['baseline_result']=='success' for v in r)==(143 if baseline=='actor'else 222)
                    assert sum(face(v) and v['reversal_result']=='success' for v in r)==226
        pilot=staged/'screen/pilot-run'
        contrasts=[r for r in rows(pilot/'contrasts.csv')if r['starts']=='all']
        for k,mean in [('actor_gradient_open',56.640625),('actor_gradient_clamp',40.625)]:
            vals=[float(v[k]) for v in contrasts]
            assert len(vals)==8 and min(vals)>0 and sum(vals)/8==mean
        for method,avg in [('actor',28.18),('retry',23.81),('reverse',23.41)]:
            both=[v for v in rows(pilot/'overall.csv') if v['method']==method]
            assert all(int(v[k])==0 for v in both if v['condition']=='open'for k in ('blocked','forced'))
            assert round(float(next(v['average_steps']for v in both if v['condition']=='clamp')),2)==avg
        print('512 starts: 350/429/434 correct under clamp and 429 for each under margin.',flush=True)
    subprocess.run([sys.executable,'-I','-B','-X','utf8','verify.py'],cwd=staged,check=True)
print('Verified the archived benchmark in a temporary working copy.')

# This route checks the integrity of the new archive with the standard library.
# verify.py validates the actual paths, measurements, selection and contrasts.
diag=root/'diagonal'
receipt=diag/'repeat'
subprocess.run([sys.executable,'-I','-B',str(diag/'provenance.py')],check=True)
def data(name):
    return json.loads((receipt/name).read_bytes())
for name,value in data('lock.json')['sha256'].items():assert digest(root/name)==value,name
assert data('START.json')['lock']==digest(receipt/'lock.json')
for name,value in data('done.json')['files'].items():assert digest(receipt/name)==value,name
assert data('baseline.json')['checked']==163840 and data('baseline.json')['mismatches']==0
assert len(list(receipt.glob('*/vol_*.npz')))==80
assert data('decision.json')['interaction_gate_passed']==all(data('decision.json')['25']['gates'].values())
print('Verified diagonal input and receipt hashes. Use verify.py for numerical verification.')
