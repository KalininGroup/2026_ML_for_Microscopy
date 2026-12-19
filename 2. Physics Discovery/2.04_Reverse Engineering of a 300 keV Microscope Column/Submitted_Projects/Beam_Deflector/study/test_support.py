"""Manufactured centroid mask checks. No instrument, solver or recorded input required."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import shutil

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from offline import records


def spot(x, y=0., radius=.5, intensity=1000):
    data=dict(pixels=int(intensity>0),control=dict(d=-1,a=3),intensity=intensity,meta=dict(electrons=1000.))
    if intensity:
        data.update(x=x,y=y,r=radius)
    return data


def refused(action, reason):
    try:
        action()
    except ValueError as exc:
        if reason in str(exc):return
        raise
    raise AssertionError('Expected refusal for '+reason)


def run():
    if not __debug__:raise RuntimeError('Execute tests without Python optimization.')
    prefix=[{} for _ in range(98)]
    def rows(*values):return prefix+list(values)
    below=math.nextafter(.03,0.)
    above=math.nextafter(.03,1.)
    first=rows(spot(below),spot(.03),spot(above),spot(.022,.022))
    flags=records.support(first)
    assert flags['visible_gun_slots']==flags['feature_gun_slots']==[1,2,3,4]
    assert flags['eligible_gun_slots']==flags['baseline_gun_slots']==[3,4]
    assert flags['limited'] and flags['baseline_limited']
    second=rows(spot(0,intensity=0),spot(1,intensity=985),spot(24.5),spot(24.,radius=3.))
    flags=records.support(second)
    assert flags['visible_gun_slots']==[2,3,4] and flags['feature_gun_slots']==[3]
    assert flags['eligible_gun_slots']==[3] and flags['baseline_gun_slots']==[4]
    third=rows(spot(24.,radius=3.),spot(.04),spot(.04),spot(.04))
    flags=records.support(third)
    assert flags['limited'] and not flags['baseline_limited']
    fourth=rows(spot(24.5),spot(.04),spot(.04),spot(.04))
    flags=records.support(fourth)
    assert not flags['limited'] and flags['baseline_limited']
    for row,reason in [(spot(.03),'optional correction'),(spot(24.,radius=3.),'optional correction'),
                       (spot(24.5),'baseline'),(spot(1,intensity=985),'optional correction')]:
        refused(lambda:records.support(rows(*[row]*4)),reason)
    with TemporaryDirectory() as tmp:
        test=Path(tmp)
        for name in records.SUPPORT_SOURCES:
            (test/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/name,test/name)
        records.check_sources(test)
        (test/'candidate.py').write_bytes(b'changed rule')
        refused(lambda:records.check_sources(test),'Unreviewed')
    print('Centroid, edge, flux, blank, baseline and correction masks and source guard passed.')


if __name__=='__main__':run()
