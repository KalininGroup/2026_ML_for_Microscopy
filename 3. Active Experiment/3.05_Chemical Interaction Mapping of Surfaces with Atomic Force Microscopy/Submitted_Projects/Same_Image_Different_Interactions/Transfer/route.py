"""Schedules and blind readout. No file from the synthetic physics enters this module."""
from pathlib import Path
from fractions import Fraction as F
import hashlib, json, math
from intervals import I, exp
from settings import HEIGHTS
from certificate import score

BASE=Path(__file__).resolve().parent
FIVE='9248d9ad51c304a3ec95a23258b3c58d0214989c5730b65b9ea0f2a4d25a7577'
PROFILE=dict(resonance_hz=30000.,reference_amplitude_pm=40.,quality_factor=2200.,
    z_settling_tau_s=.038,pll_kp_hz_per_rad=8.,pll_ki_hz_per_rad_s=300.,drift_velocity_a_per_s=[0.,0.,0.])
FIELDS='measurement_index time_s dwell_s command_x_a command_y_a command_z_a current_na frequency_shift_hz resonance_readout_hz amplitude_pm phase_error_rad'.split()
def plan(key):
    b=(BASE/'five.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==FIVE
    native=json.loads(b)
    assert native['ordinary_native_field_schema']==FIELDS
    route=[]
    for item in native['cmds']:
        z=item['xyz_a'][2]
        if key=='two' and item['kind'].startswith('science_'):
            if z not in HEIGHTS['five'][1:3]:
                continue
            z=HEIGHTS[key][HEIGHTS['five'].index(z)-1]
        route.append(dict(i=len(route)+1,kind=item['kind'],ticks=item['requested_ticks'],
                          xyz=item['xyz_a'][:2]+[z]))
    assert len(route)==dict(two=20,five=32)[key]
    assert sum(t['ticks']for t in route)==dict(two=171000,five=300600)[key]
    return route

def pose_guard(route):
    last=I('4.7')
    xy=(0.,0.)
    terminal=[]
    lateral=[]
    retract=[]
    for ix,s in enumerate(route):
        target=I(s['xyz'][2])
        newxy=tuple(float(v)for v in s['xyz'][:2])
        if xy!=newxy:
            assert s['kind']=='parked_xy' and target.l==target.h==I('4.7').l
            lateral.append(abs(last-target))
            xy=newxy
        decay=exp(-I(F(s['ticks'],30000))/I('.038'))
        last=target+(last-target)*decay
        if s['kind']=='retract':
            retract.append(abs(last-target))
        if s['kind'].endswith('terminal'):
            assert route[ix-1]['xyz']==s['xyz'] and s['ticks']==2400 and route[ix-1]['ticks']==19200
            terminal.append(abs(last-target))
    assert (len(lateral),len(retract))==(3,2)
    assert all(d<I('5e-5')for d in lateral+retract)
    assert all(d<I('8e-9')for d in terminal)
    high=lambda arr:max(arr,key=lambda v:v.h).as_str(15)[1]
    return dict(terminal_A_le=high(terminal),xy_start_A_le=high(lateral),retract_A_le=high(retract))

def decode(packet):
    key=packet['arm']
    route=plan(key)
    pose=pose_guard(route)
    trace=packet['raw']
    assert packet['profile']==PROFILE and len(trace)==len(route)+1
    reset=dict(i=0,ticks=0,kind='reset',xyz=['0','0','4.7'])
    ticks=0
    accepted=True
    pairs={t:{} for t in HEIGHTS[key]}
    refs=[]
    used=[]
    for s,row in zip([reset]+route,trace,strict=True):
        assert sorted(row)==sorted(FIELDS) and all(map(math.isfinite,row.values()))
        ticks+=s['ticks']
        assert row['measurement_index']==s['i'] and abs(row['time_s']-ticks/30000)<1e-9
        assert row['dwell_s']==s['ticks']/30000 and s['ticks']>=300*int(s['i']>0)
        x,y,z=[row['command_'+axis+'_a']for axis in 'xyz']
        assert [x,y,z]==list(map(float,s['xyz'])) and y==0.
        ok=abs(row['phase_error_rad'])<=.32 and .949<=row['amplitude_pm']/40<=1.00001
        accepted &= ok
        if s['kind'].endswith('terminal'):
            accepted &= abs(row['phase_error_rad'])<=.0001 and abs(row['amplitude_pm']-40)<=.001
            received=F.from_float(row['frequency_shift_hz'])
            if s['kind']=='science_terminal':
                assert x in (-4.,4.) and int(x) not in pairs[s['xyz'][2]]
                pairs[s['xyz'][2]][int(x)]=received
                used.append(s['i'])
            else:
                assert (x,z)==(0.,4.7)
                refs.append(received)
    assert len(refs)==2 and len(used)==2*len(pairs) and trace[-1]['command_z_a']==4.7
    assert packet['count']==len(route) and packet['elapsed_s']==trace[-1]['time_s']
    accepted &= abs(refs[0]-refs[1])<=F('.001')
    y=[pair[4]-pair[-4]for pair in pairs.values()]
    return dict(cmds=len(route),charged_ticks=ticks,simulator_elapsed_s=trace[-1]['time_s'],paid_HOME=True,
        model_pose=pose,retained_ordinals=used,paired_Hz_ascending=[float(v)for v in y],
        observed_guard=accepted,home_closure_Hz=float(abs(refs[0]-refs[1])),
        certificate=score(key,y)if accepted else dict(proposal='WITHHOLD'))
