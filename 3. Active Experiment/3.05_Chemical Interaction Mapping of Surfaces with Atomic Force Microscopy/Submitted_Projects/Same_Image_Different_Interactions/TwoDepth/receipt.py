"""Truth integration after the ordinary-only measurement decisions have been committed."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns as tick
from datetime import datetime, timezone
import json
from truth import audit_orientation, qualify
from route import decode,plan
from branch import bounds

BASE=Path(__file__).resolve().parent
ORDER=('A-two','B-five','A-five','B-two')
SIGNS={'A':-1,'B':1}

def read(p):
    return json.loads(p.read_text())
def save(p,a):
    with p.open('x')as f:json.dump(a,f,indent=2,sort_keys=True,allow_nan=False)
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def utc():
    return datetime.now(timezone.utc).isoformat()
def check_inputs():
    assert __debug__
    for name,h in read(BASE/'LOCK.json')['files'].items():
        assert sha(BASE/name)==h, name
    pre=read(BASE/'preflight.json')
    assert bounds()==pre['admission']
    for arm in ('two','five'):
        assert pre['schedules'][arm]['commands']==plan(arm)
    for slot in SIGNS:
        t=pre['tables'][slot]
        assert t['checked_knots']==1204 and t['native_input_span_Hz']<6 and t['max_z_slope_Hz_A']<100
        assert float(t['max_knot_error_Hz_le'])<1e-10
    return pre

def adjudicate(folder, key):
    sub=folder/key
    slot,arm=key.split('-')
    packet=read(sub/'raw.json')
    assert packet['arm']==arm
    blind=decode(packet)
    assert blind==read(sub/'blind.json')
    truth=audit_orientation(SIGNS[slot])
    qa=qualify(packet['raw'],plan(arm),SIGNS[slot])
    label=blind['certificate']['proposal']
    decision=label if qa['pass_receiver']and blind['observed_guard'] else 'WITHHOLD'
    return dict(expected=truth['correct_band'],decision=decision,correct=decision==truth['correct_band'],
        wrong=decision not in ('WITHHOLD',truth['correct_band']),withhold=decision=='WITHHOLD',
        paired_Hz=blind['paired_Hz_ascending'],simulator_s=blind['simulator_elapsed_s'],ticks=blind['charged_ticks'],
        receiver=qa,pose_bounds=blind['model_pose'],host_ordinal=ORDER.index(key)+1,
        observed_guard=blind['observed_guard'],certificate=blind['certificate'],paid_cmds=blind['cmds'])
def summarize(rows):
    assert set(rows)==set(ORDER)
    for x in rows.values():assert abs(x['simulator_s']-x['ticks']/30000)<1e-9
    quality={arm:{name:sum(rows[s+'-'+arm][name]for s in SIGNS)for name in ('correct','wrong','withhold')}
              for arm in ('two','five')}
    win=all(t['correct']==2 and not t['wrong'] and not t['withhold']for t in quality.values())and all(
        rows[s+'-two']['ticks']<rows[s+'-five']['ticks']for s in SIGNS)
    return dict(accept=win,quality=quality,rows=rows,total_simulated_ticks=sum(t['ticks']for t in rows.values()))
def seal(folder,files):
    return {str(p.relative_to(folder)):sha(p)for p in sorted(files)}
