"""Check inputs, calibration, isolation, and optional native equivalence on an analytical drawing."""
import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import interface as api
from interface import compare, benchmark as b, np


def refuses(handler, *args):
    try:
        handler(*args)
    except (ValueError, OSError, ArithmeticError):
        return
    raise AssertionError('A malformed input was accepted')


def invoke(packet, path, arm='both', lib=None, field=1, fraction='20'):
    args=SimpleNamespace(input=packet,out=path,arm=arm,library=lib,fraction=fraction,field_id=field)
    with contextlib.redirect_stdout(io.StringIO()):
        api.packet(args)
    return json.loads(path.read_bytes())


def tests(root,lib):
    import gates, math
    below=math.nextafter(128.,0.)
    for h,first in [(below,1),(128.,2),(math.nextafter(128.,math.inf),2),(19200.,None)]:
        result=gates.inspect(h)
        assert result['minimum_possible_nonempty_count']==first
        assert result['rank1_endpoint_possible']==(first==1)
    for invalid in (-1,math.inf,math.nan):
        refuses(gates.inspect,invalid)
    # One isolated high signal is enough below the first strict boundary, never at equality.
    table=np.zeros(19200)
    values=np.zeros((150,3))
    values[0,2]=1.
    take=lambda h:api.policy.take(values,'continuous',{'continuous':dict(gate=h,table=table)})
    assert take(below)==1 and take(128.)==0
    values[1,2]=1.
    assert take(128.)==2
    profile=gates.profiles()
    assert profile['15']['completed']['gate']==128. and not profile['15']['completed']['rank1_endpoint_possible']
    assert [profile['20'][a]['gate'] for a in ('direct','completed')]==[32.,64.]
    assert gates.profiles(['20'],native=True)['20']==profile['20']
    print('PASS strict singleton limit, adjacent floats, 150-site cap and native agreement.')
    full,reference = compare.illustration.synthetic()
    check = api.Continuous()
    assert full.shape==(1024,1024) and reference.shape==(97,2)
    calls={'clean':((99,99),(98,97),(100,98),(99,98),(99,100)),
           'read_noise':((78,76),(97,97),(99,97),(100,97),(105,103))}
    sizes=(104858,157286,183501,209715,262144)
    for j,pct in enumerate(compare.SPECS):
        for stress in calls:
            z,m,_,_=b.draw(full,1,pct,stress)
            assert m.sum()==sizes[j] and np.isnan(z[~m]).all()
            assert np.array_equal(np.isfinite(z),m)
            baseline=check.pair(z,m,pct,False)
            assert all(x['status']=='issued' for x in baseline.values())
            assert tuple(baseline[k]['flags'] for k in ('direct','completed'))==calls[stress][j]
            assert baseline['direct']['geometry']==baseline['completed']['geometry']
    packet,mask,_,_=b.draw(full,1,'20','clean')
    hidden=full.copy()
    hidden[~mask]=1.e6
    check_z,check_m,_,_=b.draw(hidden,1,'20','clean')
    assert check_z.tobytes()==packet.tobytes() and np.array_equal(mask,check_m)
    # The direct arm must still work if reconstruction is entirely unavailable.
    with patch.object(compare.reference,'reconstruct',side_effect=AssertionError('completion entered')):
        r=check.pair(check_z,check_m,'20',False,requested='direct')
        assert list(r)==['direct'] and r['direct']['flags']==99
    raw=root/'packet.npy'
    np.save(raw,packet,allow_pickle=False)
    original=invoke(raw,root/'comparison.json')
    assert original['outputs']['direct']['sites']==[dict(x_px=x,y_px=y,score=s)
        for x,y,s in r['direct']['ranked'][:99]]
    for arm in ('direct','completed'):
        alone=invoke(raw,root/(arm+'.json'),arm)
        assert alone['outputs']=={arm:original['outputs'][arm]}
    csv_path=root/'readings.csv'
    compare.readings.write_csv(csv_path,mask,packet)
    alternative=invoke(csv_path,root/'from-csv.json')
    assert alternative==original
    refuses(invoke,raw,root/'comparison.json')
    refuses(invoke,raw,root/'bad-support.json','both',None,2)
    refuses(invoke,raw,root/'bad-size.json','both',None,1,'17.5')
    refuses(compare.prescribed,'20',-1)
    refuses(compare.prescribed,'20',2**32)
    dense=root/'not-sparse.npy'
    np.save(dense,full,allow_pickle=False)
    refuses(invoke,dense,root/'dense.json')
    flat=root/'flat.npy'
    np.save(flat,np.where(mask,np.float32(1),np.float32(np.nan)),allow_pickle=False)
    refused=invoke(flat,root/'flat.json')
    assert all(v['status']=='withheld' and v['count'] is None and not v['sites']
               for v in refused['outputs'].values())
    with csv_path.open('a') as f:f.write('1,1,7\n')
    refuses(invoke,csv_path,root/'bad-csv.json')
    if lib is not None:
        fast=invoke(raw,root/'native.json',lib=lib)
        assert fast['backend']=='native'
        assert fast['observed_sha256']==original['observed_sha256']
        for arm in ('direct','completed'):
            a,b0=fast['outputs'][arm],original['outputs'][arm]
            assert a['status']==b0['status']=='issued' and a['count']==b0['count']
            def coords(q):return np.array([[z['x_px'],z['y_px'],z['score']] for z in q['sites']])
            assert np.allclose(coords(a),coords(b0),rtol=1.1e-10,atol=1.1e-9)
        print('PASS locally compiled 20% coordinates and scores versus the calibrated reference.')
    print('PASS five masks, two views, same-geometry fits, zero hidden dependence, direct-only separation, CSV and NPY, refusals.')


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('--library',type=Path)
    with tempfile.TemporaryDirectory() as temp:tests(Path(temp),p.parse_args().library)
