"""Verify run identities, scores and accounting across two independently prepared runs."""
import json, csv, hashlib, sys, datetime
from pathlib import Path
if not __debug__: raise SystemExit('Run with assertions enabled.')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def load(p): return json.loads(p.read_bytes())
def validated(p):
    assert sha(p/'lock.json') == '36b0b50e7f6e6523a0f2d47faac649535443c683ae6ae78dadfeedd4a11c7ae9'
    for k,h in load(p/'lock.json')['files'].items(): assert sha(p/k)==h,k
    q=p/'results'
    record=load(q/'verification.json')
    assert record['lock']==sha(p/'lock.json')
    for k,h in record['files'].items(): assert sha(q/k)==h,k
    for ds in ('experimental','synthetic','wei','blur'):
        z=q/ds
        receipt=load(z/'seal.json')
        for k,r in [('trained_sha',q/'trained.json'),('prediction_sha',z/'ranking.json'),
                    ('selected',z/'selected.json'),('inference',z/'inference.json')]:
            assert receipt[k]==sha(r),(ds,k,r)
        assert load(z/'scores.json')['started'] >= receipt['at']
    return record
def strip(p):
    if p.name=='batches.csv':
        with p.open(encoding='utf8') as f:
            return [{k:v for k,v in x.items() if k!='seconds'} for x in csv.DictReader(f)]
    omit={'inference.json':('start','finish','seconds'), 'scores.json':('at','started'),
          'seal.json':('at','trained_sha','inference'), 'trained.json':('at',)}
    return {k:v for k,v in load(p).items() if k not in omit[p.name]}
def compare(a,b):
    x,y=validated(a),validated(b)
    assert a.resolve()!=b.resolve()
    assert x['checks']==y['checks'] and x['files'].keys()==y['files'].keys()
    different=[]
    for k,h in x['files'].items():
        if h!=y['files'][k]:
            assert strip(a/'results'/k)==strip(b/'results'/k),k
            different.append(k)
    return dict(first=x['at'],second=y['at'],lock=x['lock'],total=len(x['files']),
        byte_identical=len(x['files'])-len(different),time_or_receipt_only=different,
        all_checks_identical=True,inputs=sum(r['images']for r in x['checks'].values()),
        replay_verification_sha=sha(b/'results/verification.json'))
if __name__=='__main__':
    print(json.dumps(compare(Path(__file__).parent.resolve(),Path(sys.argv[1]).resolve()),indent=2))
