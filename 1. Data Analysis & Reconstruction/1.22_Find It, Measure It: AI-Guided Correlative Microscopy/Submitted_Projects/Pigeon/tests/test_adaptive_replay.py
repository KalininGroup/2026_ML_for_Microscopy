import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pytest
from afmflow.adaptive_replay import replay, digest, read_run


def fixture(cu=.9, h0=50, h1=20, coverage=1, assigned=1):
    p=dict(priority='1',category='target hypothesis',x_eds_pixel='5',y_eds_pixel='6',execution_status='MANUAL REVIEW REQUIRED; NO STAGE COMMAND')
    resolved=assigned>=.8
    a=dict(p,common_coverage=str(coverage),evaluable=str(coverage>=.8),assigned_fraction=str(assigned),chemistry_resolved=str(resolved),cu_higher_fraction_assigned=str(cu),relief_saved_nm=str(h0),relief_offset_nm=str(h1),joint_saved=str(resolved and cu>=.5 and h0>=31.45),joint_offset=str(resolved and cu>=.5 and h1>=31.45),joint_both=str(resolved and cu>=.5 and min(h0,h1)>=31.45))
    return [p],[a]


def test_sensitive():
    e,r,m=replay(*fixture(),credits=3)
    assert m['spent']==3 and m['registration_sensitive']==1 and m['joint_hits_both']==0
    assert len(e)==2


def test_unresolved():
    e,r,m=replay(*fixture(assigned=0),credits=3)
    assert m['afm_queries']==0 and r[0]['status']=='CHEMISTRY UNRESOLVED'


def test_missing():
    e,r,m=replay(*fixture(coverage=.3),credits=3)
    assert r[0]['status']=='UNTESTED' and m['spent']==1


def test_wrong_chemistry():
    e,r,m=replay(*fixture(cu=.1),credits=3)
    assert m['afm_queries']==0


def test_budget():
    e,r,m=replay(*fixture(),credits=2)
    assert m['spent']==1 and r[0]['status']=='AFM DEFERRED — budget'


def test_joint():
    e,r,m=replay(*fixture(h1=55),credits=3)
    assert m['joint_hits_both']==1


def test_mismatched_roi():
    p,a=fixture();a[0]['x_eds_pixel']='7'
    with pytest.raises(ValueError):replay(p,a)


def test_inconsistent_endpoint():
    p,a=fixture();a[0]['joint_both']='True'
    with pytest.raises(ValueError):replay(p,a)


def test_bad_cost():
    with pytest.raises(ValueError):replay(*fixture(),eds_cost=0)


def test_low_relief():
    e,r,m=replay(*fixture(h0=10,h1=12),credits=3)
    assert r[0]['status']=='RELIEF NOT SUPPORTED'
