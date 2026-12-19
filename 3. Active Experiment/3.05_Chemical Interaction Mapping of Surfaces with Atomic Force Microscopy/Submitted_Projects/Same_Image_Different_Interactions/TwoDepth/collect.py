"""One uninterrupted accounted API session. Knows schedule and anonymous table path only."""
from time import perf_counter_ns as tick
t0=tick()
import sys, json, os
from pathlib import Path
from dataclasses import asdict
from route import plan, decode, PROFILE
from native_reader import verified_class

def main():
    assert __debug__
    vend, h5, key, place=sys.argv[1:]
    dest=Path(place)
    clock=[]
    trace=[]
    def note(label):
        clock.append([label,tick()-t0])
    def flush():
        with (dest/'raw.json').open('x')as f:
            json.dump(data,f,allow_nan=False,indent=2)
    data=dict(arm=key,raw=trace)
    try:
        route=plan(key)
        Simulator=verified_class(vend)
        note('code_ready')
        with Simulator(h5,quality_factor=2200.,z_settling_tau_s=.038,pll_kp_hz_per_rad=8.,
                   pll_ki_hz_per_rad_s=300.,drift_velocity_a_per_s=(0.,0.,0.))as inst:
            note('opened')
            settings=json.loads(json.dumps(asdict(inst.get_settings())))
            assert settings==PROFILE
            data['profile']=settings
            note('reset_begin')
            trace.append(asdict(inst.reset(0.,0.,4.7)))
            note('reset_end')
            for t in route:
                x,y,z=map(float,t['xyz'])
                trace.append(asdict(inst.measure(x,y,z,t['ticks']/30000)))
                note('command_'+str(t['i']))
            assert trace==[asdict(e)for e in inst.get_history()]
            data.update(elapsed_s=inst.elapsed_time_s,count=inst.measurement_count)
        note('closed')
    finally:
        flush()
    note('raw_saved')
    score=decode(json.loads((dest/'raw.json').read_bytes()))
    with (dest/'blind.json').open('x')as f:
        json.dump(score,f,indent=2,sort_keys=True,allow_nan=False)
    note('decision_saved')
    with (dest/'stamps.json').open('x')as f:json.dump(clock,f,indent=2)
if __name__=='__main__':
    main()
