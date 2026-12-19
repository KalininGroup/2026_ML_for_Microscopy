"""Guarded JSON-lines interface for a host agent or an automated protocol."""
import sys
import json
import csv
import time
import os
from pathlib import Path
import numpy as np
from policy import acquire, METHODS
from plant import load, instrument
from reconstruct import reconstruct, HEIGHT


def execute(request, data):
    if set(request)!={'method','cap_s'} or request['method'] not in METHODS or request['cap_s'] not in (30,60,120,180):
        raise ValueError('Use a registered method and 30, 60, 120 or 180 s cap')
    method,cap = request['method'],request['cap_s']
    directory = Path('runs/agent')/str(time.time_ns())
    directory.mkdir(parents=True)
    measure = instrument(data,(0.,0.,0.),0,2026)
    used = 0.
    with (directory/'actions.jsonl').open('w') as log:
        def guarded(x,y,z,dt):
            nonlocal used
            if not (0<=x<=19.9 and 0<=y<=19.9 and 0<=z<=30 and 0<dt<=.18 and used+dt<=cap+1e-7):
                raise ValueError('position or time limit exceeded')
            d,p = measure(x,y,z,dt)
            if not np.isfinite([d,p]).all():
                raise ValueError('invalid observation')
            used+=dt
            print(json.dumps(dict(x=x,y=y,z=z,dwell=dt,time=used,drive=d,phase=p)),file=log)
            return d,p
        trace = acquire(guarded,method,cap)
    with (directory/'trace.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow('t_s x_A y_A z_A dwell_s action drive_Hz phase_rad estimated_Hz'.split())
        writer.writerows(trace)
    u,f,df = reconstruct(trace)
    if not np.isfinite([u,f]).all():
        raise ValueError('incomplete reconstruction')
    w = u[...,:21]-u[...,20,None]-(4-HEIGHT[:21]*.01)*f[...,20,None]*.624150907
    np.savez(directory/'field.npz',u=u,f=f,w=w,df=df)
    result=dict(**request,job=os.getpid(),status='complete',stop='allocated commands exhausted',
                commands=len(trace),seconds=used,directory=str(directory))
    (directory/'receipt.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    data = load()
    for line in sys.stdin:
        try:
            result = execute(json.loads(line),data)
        except (ValueError,TypeError,KeyError) as err:
            result = dict(status='rejected',reason=str(err))
        print(json.dumps(result),flush=True)
