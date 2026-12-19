"""Audit the exact opening failure and metadata-only change, without a vendor dependency."""
import sys
from pathlib import Path
if not __debug__:
    raise RuntimeError('Enable assertions')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import ROOT,read,digest,seal,rawfiles,ORDER,header

def verify():
    lock,roster=header()
    first=ROOT/'opening'
    old=first/'records'
    assert digest(first/'LOCK.json')=='965b7923d473b38b57b07ea4c2d6b5112a38b07794461c31d35e855ff5958ff4'
    assert digest(old/'seal.json')=='8240b08d509d39464fdb6cde458eeeb03440099cc33bb9e9824629337f3ec87c'
    assert read(old/'seal.json')==seal(old,[f for f in old.rglob('*') if f.is_file() and f!=old/'seal.json'])
    assert read(old/'forecast-seal.json')['files']==seal(old,rawfiles(old))
    before=read(first/'LOCK.json')
    for k,v in before.items():
        if k not in ('files','experiment','frozen_utc'):
            assert lock[k]==v,k
    for k,v in before['files'].items():
        if k=='tables.py':
            assert digest(first/k)==v
            orig=(first/k).read_bytes()
            a=b'Synthetic conservative patterned surface'
            b=b'Clean continuous synthetic conservative patterned surface'
            assert orig.count(a)==1 and orig.replace(a,b)==(ROOT/k).read_bytes()
        else:
            assert digest(ROOT/k)==v and lock['files'][k]==v,k
    clock=read(old/'timing.json')
    assert clock['failed']=={key:'worker status 1' for key in ORDER}
    assert read(old/'roster.json')==roster
    for key in ORDER:
        assert read(old/key/'raw.json')=={'arm':key.split('-')[1],'raw':[]}
        assert not (old/key/'blind.json').exists()
    print('Original batch failed with ten empty histories before reset.',clock['through_grading_ns']/1e9,'host s.')
    print('All scientific settings, seed, numerical code and scoring files preserved. Only the HDF5 description was fixed.')
    return old

if __name__=='__main__':
    old=verify()
    after=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'records'
    if not (after/'seal.json').is_file():
        raise RuntimeError('Continuation result needed for post-acquisition comparison.')
    for f in ('inputs.json','roster.json','truth.json'):
        assert (old/f).read_bytes()==(after/f).read_bytes()
    c=read(after/'timing.json')
    prior=read(old/'timing.json')
    assert c['utc_start']>prior['utc_finish']
    print('All input digests, exact roster and independent truths are byte-identical.')
    print('Combined batch wall seconds, excluding the interval between batches',
          (prior['through_grading_ns']+c['through_grading_ns'])/1e9)
