import sys, json, hashlib
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import run_pigeon_assistant as app

def payload(field='brass',goal='cu_with_relief',**kwargs):
    return {'field':field,'goal':goal,'budget':5,'exploration':0,'reveal':False,**kwargs}

def test_dispatch(tmp_path):
    args=app.command(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path/'new',payload(reveal=True))
    assert args[1].endswith('run_request_planner.py') and '--reveal' in args
    args=app.command(tmp_path,tmp_path,tmp_path,tmp_path,tmp_path/'new',payload('wire_afm','ta_signal_anomaly'))
    assert args[1].endswith('run_material_planner.py') and '--reveal' not in args

@pytest.mark.parametrize('bad',[{'field':'../bad'},{'goal':'--help'},{'budget':21},{'budget':True},{'exploration':6},{'reveal':'true'},{'other':'x'}])
def test_bad_request(bad):
    with pytest.raises(ValueError): app.validate(payload(**bad))

def test_reveal_guard():
    with pytest.raises(ValueError): app.validate(payload('polymer_fine','mechanical_contrast',reveal=True))
    with pytest.raises(ValueError): app.validate(payload(goal='relief',reveal=True))

def test_manifest_and_no_commands(tmp_path):
    d=tmp_path/'wire_afm';d.mkdir()
    p=d/'measurement_plan.csv';p.write_text('priority,stage_commands_allowed\n1,False\n')
    (d/'measurement_plan.png').write_bytes(b'test')
    m={'field':'wire_afm','goal':'ta_signal_anomaly','status':'HUMAN REVIEW ONLY','registration_gate':'BLOCKED','requested_budget':5,'plan_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    (d/'manifest.json').write_text(json.dumps(m))
    q=payload('wire_afm','ta_signal_anomaly')
    assert app.load_plan(tmp_path,q)['selected']==1
    p.write_text('priority,stage_commands_allowed\n1,True\n')
    with pytest.raises(ValueError,match='checksum'): app.load_plan(tmp_path,q)
    m['plan_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();(d/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='execution flag'): app.load_plan(tmp_path,q)
