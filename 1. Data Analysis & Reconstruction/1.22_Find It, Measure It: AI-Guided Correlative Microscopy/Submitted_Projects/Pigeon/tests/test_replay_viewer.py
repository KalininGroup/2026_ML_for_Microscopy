import sys, csv, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import pytest
from afmflow.adaptive_replay import digest,replay
from run_replay_viewer import verify_run,render


def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


@pytest.fixture
def run(tmp_path):
    p=tmp_path/'plan';r=tmp_path/'replay';p.mkdir();r.mkdir()
    row=dict(priority='1',category='target hypothesis',x_eds_pixel='5',y_eds_pixel='6',execution_status='NO STAGE COMMAND')
    a=dict(row,common_coverage='1',evaluable='True',assigned_fraction='1',chemistry_resolved='True',cu_higher_fraction_assigned='.9',relief_saved_nm='14.85',relief_offset_nm='42.89',joint_saved='False',joint_offset='True',joint_both='False')
    write_csv(p/'request_plan.csv',[row]);write_csv(p/'retrospective_reveal.csv',[a]);sha=digest(p/'request_plan.csv')
    (p/'request_manifest.json').write_text(json.dumps(dict(goal='cu_with_relief',frozen_plan_sha256=sha,requested_budget=1)))
    (p/'reveal_manifest.json').write_text(json.dumps(dict(plan_sha256=sha,endpoint='31.45 nm')))
    e,o,s=replay([row],[a],credits=10,eds_cost=1,afm_cost=2)
    write_csv(r/'event_log.csv',e);write_csv(r/'roi_outcomes.csv',o)
    (r/'adaptive_manifest.json').write_text(json.dumps(dict(**s,eds_cost=1,afm_cost=2,input_sha256={f.name:digest(f) for f in p.iterdir()},output_sha256={f.name:digest(f) for f in r.iterdir()})))
    return p,r


def test_verified(run):
    d=verify_run(*run);assert len(d['events'])==2 and d['stats']['remaining']==7
    assert d['outcomes'][0]['status']=='REGISTRATION SENSITIVE'


def test_changed_input(run):
    p,r=run;(p/'reveal_manifest.json').write_text((p/'reveal_manifest.json').read_text()+' ')
    with pytest.raises(ValueError,match='inputs differ'):verify_run(p,r)


def test_changed_output(run):
    p,r=run;(r/'event_log.csv').write_text((r/'event_log.csv').read_text()+'\n')
    with pytest.raises(ValueError,match='checksum mismatch'):verify_run(p,r)


def test_changed_stats(run):
    p,r=run;f=r/'adaptive_manifest.json';m=json.loads(f.read_text());m['spent']=9;f.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='statistic mismatch'):verify_run(p,r)


def test_html_escapes():
    html=render({'test':'</script><script>alert(1)</script>'})
    assert '</script><script>alert(1)' not in html and '\\u003c/script' in html


def test_optional_map(run):
    p,r=run;(p/'request_plan.png').write_bytes(b'test')
    assert verify_run(p,r)['image']=='data:image/png;base64,dGVzdA=='
