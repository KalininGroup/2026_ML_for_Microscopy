"""Confirm the two archives differ only in launcher paths and timestamps."""
from pathlib import Path
import hashlib, json
from datetime import datetime

D=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    return json.loads(p.read_bytes())

def verify_archives():
    if not __debug__:raise SystemExit('Run without -O')
    original=D/'results'
    repeat=D/'repeat'
    first=load(original/'lock.json')
    second=load(repeat/'lock.json')
    assert sha(original/'lock.json')=='fd983bf513857cad83794d18379a1bc37b444b49ea26d6a7c112ddd1c59f753f'
    old=D/'initial_verifier.py.txt'
    assert sha(old)==first['sha256']['diagonal/verify.py']
    assert old.read_bytes().replace(b"default=HERE/'results'",b"default=ROOT/'repeat'")== (D/'verify.py').read_bytes()
    for folder,lock in ((original,first),(repeat,second)):
        for f,h in lock['sha256'].items():
            src=old if folder==original and f=='diagonal/verify.py' else D.parent/f
            assert sha(src)==h,f
        start=load(folder/'START.json')
        assert start['lock']==sha(folder/'lock.json')
        base=load(folder/'baseline.json')
        assert base['checked']==163840 and base['mismatches']==0
        done=load(folder/'done.json')
        assert lock['at']<=start['at']<=base['at']<=done['at']
        listing={f'{c}/vol_{i:02}.npz' for c in (15,25) for i in range(1,41)}
        assert set(done['files'])==listing|{'lock.json','START.json','baseline.json'}
        for f,h in done['files'].items():assert sha(folder/f)==h,f
    assert load(original/'done.json')['at']<second['at']
    for name in sorted(listing|{'decision.json','volumes.json'}):
        assert sha(original/name)==sha(repeat/name),name
    print('Original and repeated run match for 80 receipt files, both result tables and the scoring rules.')

if __name__=='__main__':verify_archives()

