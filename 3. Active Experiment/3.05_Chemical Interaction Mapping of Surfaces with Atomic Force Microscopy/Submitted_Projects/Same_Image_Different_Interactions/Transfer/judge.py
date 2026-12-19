"""R2 closed protocol. Be conservative about missing qualification or withdrawals."""
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from hashlib import sha256
import json
from family import ORDER, SLOTS, TARGET, roster
from physical import check_truth, qualify
from route import decode, plan, pose_guard
from branch import bounds
from settings import HEIGHTS, TV, KAPPA, EPS
from native_reader import ARCHIVE
from fractions import Fraction as F

ROOT=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text())
def save(p,value):
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=True,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
def utc():
    return datetime.now(timezone.utc).isoformat()
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def seal(folder,files):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(files)}
def rawfiles(folder):
    return [p for key in ORDER for p in (folder/key).glob('*') if p.is_file()]
def header():
    if not __debug__:
        raise RuntimeError('Requires assertions enabled')
    lock=read(ROOT/'LOCK.json')
    for k,h in lock['files'].items():
        assert digest(ROOT/k)==h,k
    assert ARCHIVE==lock['vendor_sha256']
    assert HEIGHTS['two']==('3.7473288486','4.1000000000')
    assert (TV,KAPPA,EPS)==(F('115.532'),F('.1335147195'),F('.021'))
    assert list(ORDER)==lock['order'] and TARGET==lock['target']
    assert len(ORDER)==10 and set(ORDER)=={s+'-'+a for s in SLOTS for a in HEIGHTS}
    assert bounds()==lock['ode']
    for a in HEIGHTS:
        assert plan(a)==lock['schedules'][a]
        assert pose_guard(plan(a))==lock['pose'][a]
    return lock,roster(lock['draw_key_hex'])

def matched_grade(key,folder,model,truth,inputs,failures):
    slot,arm=key.split('-')
    label=truth[slot]['truth']
    ref=label if label in ('near','far') else 'WITHHOLD'
    qa={}
    sub=folder/key
    if key in failures:
        return dict(truth=label,decision='WITHHOLD',outcome='procedure_failure',success=False,
                    failure=failures[key],proposal='unavailable')
    packet=read(sub/'raw.json')
    assert packet['arm']==arm
    decision=decode(packet)
    assert read(sub/'blind.json')==decision
    qa=qualify(packet,model[slot])
    trial=decision['certificate']
    ok=all([inputs[slot]['admitted'],truth[slot]['in_class'],decision['observed_guard'],qa['receiver_ok']])
    proposal=trial['proposal']
    actual=proposal if ok else 'WITHHOLD'
    if not ok:
        outcome='qualification_failure'
    elif actual=='WITHHOLD':
        outcome='correct_withhold' if ref==actual else 'missed_positive'
    elif actual==ref:
        outcome='correct_call'
    else:
        outcome='false_call'
    return dict(truth=label,decision=actual,proposal=proposal,outcome=outcome,
                success=ok and actual==ref,receiver=qa,admitted=ok,
                paid_commands=decision['cmds'],elapsed_s=decision['simulator_elapsed_s'],
                charged_ticks=decision['charged_ticks'],paired_Hz=decision['paired_Hz_ascending'],
                guard=decision['observed_guard'],model_pose=decision['model_pose'],
                work_lower_ueV=trial.get('guaranteed_lower_ueV'))

def summarize(truth,rows):
    intended=all(truth[s]['truth']==TARGET[s] for s in SLOTS)
    cells={}
    for arm in ('two','five'):
        group=[rows[s+'-'+arm] for s in SLOTS]
        count=Counter(r['outcome'] for r in group)
        cells[arm]=dict(outcomes={k:count[k] for k in ['correct_call','correct_withhold','missed_positive',
                                          'false_call','qualification_failure','procedure_failure']},
                 calls=sum(x['decision']!='WITHHOLD' for x in group),
                 withholds=sum(x['decision']=='WITHHOLD' for x in group),
                 total_completed_ticks=sum(x.get('charged_ticks',0) for x in group),
                 total_completed_commands=sum(x.get('paid_commands',0) for x in group))
    joint=intended and all(r['success'] for r in rows.values()) and all(
          rows[s+'-two']['charged_ticks']<rows[s+'-five']['charged_ticks'] for s in SLOTS)
    return dict(joint_success=joint,all_expected_strata_verified=intended,arms=cells,rows=rows)
