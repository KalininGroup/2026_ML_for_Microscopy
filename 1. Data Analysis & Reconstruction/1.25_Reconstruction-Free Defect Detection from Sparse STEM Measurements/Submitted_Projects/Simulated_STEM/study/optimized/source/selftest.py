"""Deterministic checks without archived data. Optional parity check using your own local build."""
import argparse,hashlib,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
def verify():
    if not __debug__:raise RuntimeError('Use python without -O')
    for file in ('SHA256SUMS','TIMED.sha256'):
        for line in (HERE/file).read_text().splitlines():
            h,name=line.split(None,1)
            p=HERE/name
            if p.parent!=HERE or p.is_symlink() or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:
                raise ValueError('Missing or modified source '+p.name)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,help='optional path to a trusted local kernel directory')
    args=parser.parse_args()
    verify()
    import readers20 as r
    import fixture,read_packet
    import numpy as np
    z,m=fixture.packet();f=z.copy();f[m]=0.
    n=z.copy();n[m]=np.nan
    assert int(m.sum())==209715 and np.array_equal(m,r.prescribed(1))
    before=z.tobytes()
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'fixture.npy'
        np.save(p,z,allow_pickle=False)
        v,mask=read_packet.saved(p,1)
        assert np.array_equal(v,z,equal_nan=True) and np.array_equal(mask,m)
    for arm in ('direct','completed'):
        result=r.read(z,m,arm)
        assert result['status']=='issued' and len(result['ranked'])==150
        scores=np.asarray(result['ranked'])[:,2]
        assert np.isfinite(scores).all() and np.all(np.diff(scores)<=0)
        assert result['calls']['continuous']==len(result['reported']) and not result['fallback']
        assert result['image'][m].tobytes()==z[m].tobytes()
        assert r.read(f,m,arm)['status']=='withheld'
        for x,k in ((z,r.prescribed(2)),(z.astype(float),m),(n,m)):
            try:r.read(x,k,arm)
            except ValueError:pass
            else:raise AssertionError('Malformed fixture accepted')
        book=r.RULEBOOK[arm]
        minimum=np.array(book['continuous']['minimum'])
        assert np.all(np.diff(minimum)<=0)
        assert r.decisions(minimum,arm)['continuous']==0
        assert r.decisions(np.nextafter(minimum,np.inf),arm)['continuous']==150
        assert r.decisions(np.full(150,4.25),arm)['archived']==0
        assert r.decisions(np.full(150,book['tuned']['H']),arm)['tuned']==0
        print(arm,'reference Continuous count',len(result['reported']))
    assert before==z.tobytes()
    print('PASS deterministic reference, same positions, boundaries and refusals.')
    if args.library:fixture.check(r.Native(args.library))
if __name__=='__main__':main()
