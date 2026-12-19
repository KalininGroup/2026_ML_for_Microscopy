"""Compute and validate two interaction choices. One external process per point."""
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import argparse,sys,queue,json,os,time,subprocess
from cascade_hunters.params import write_params
import cascade_hunters as ch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'design'))
from sweep_extension import pack,clock

FIELDS=('HF','HF2')
def plan(reference=False):
    points=sorted((round(r['theta']*100),round(r['eps']),round(r['w0w1']*10)) for r in ch.theory_index())
    assert len(set(points))==86 and len(points)==86
    if reference:points=[(105,6,8)]
    return [p+(field,) for p in points for field in FIELDS]

def key(t,e,r,mode):
    return 'th%03d_e%02d_r%d_%s'%(t,e,r,mode)

def run(a,p,dev):
    t,e,r,f=p
    loc=a.out/key(*p);loc.mkdir(exist_ok=True,parents=True)
    tag=loc/'finished.json'
    if tag.exists():
        doc=json.loads(tag.read_text())
        assert (doc['theta'],doc['eps'],doc['w0w1'],doc['T'])==(t/100.,e,r/10.,11.6)
        assert json.loads((loc/'projection.json').read_text())['field']==f
        return
    if list((loc/'states').glob('nu_*.npz')):raise RuntimeError('Partial calculation under '+str(loc))
    write_params(str(loc/'params.json'),t/100.,e,r/10.)
    print(clock(),str(loc),dev,flush=True)
    argv=[sys.executable,'-u',str(HERE/'worker.py'),'--solver',str(a.solver),'--field',f,
          '--mode','sweep','--folder',str(loc),'--device',str(dev)]
    started=clock()
    t0=time.perf_counter()
    with (loc/'progress.log').open('w') as stream:
        rv=subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT)
    (loc/'execution.json').write_text(json.dumps(dict(backend='cuda',field=f,device=dev,started=started,
                    seconds=time.perf_counter()-t0,exit_code=rv.returncode),indent=2)+'\n')
    rv.check_returncode()
    log=(loc/'progress.log').read_text()
    for msg in ('Not the verified symmetric orbital field','Filling vs integrated matrix disagreement',
                'outside the verified block form','Incompatible LMF source'):
        if msg in log:raise RuntimeError(msg)
    pack(loc,t/100.,e,r/10.,11.6)

def verify(a,points,final):
    rows=[]
    for p in points:
        loc=a.out/key(*p)
        if not (loc/'finished.json').exists():
            if final:raise RuntimeError('Unfinished trajectory: '+str(loc))
            continue
        path=loc/'cpu_check.json'
        if not path.exists():
            subprocess.run([sys.executable,str(HERE/'worker.py'),'--solver',str(a.solver),'--field',p[-1],
                 '--mode','verify','--folder',str(loc),'--threads',str(a.threads)],check=True)
        record=json.loads(path.read_text())
        record.pop('rows')
        po=json.loads((loc/'projection.json').read_text())
        assert po['field']==p[-1] and record['max_cpu_difference']<5e-9 and po['max_projection_error']<1e-10
        rows.append(dict(name=key(*p),**po,**record))
    assert rows
    out='verification.json' if final else 'partial.json'
    (a.out/out).write_text(json.dumps(rows,sort_keys=True,indent=2)+'\n')
    print(len(rows),'trajectories',sum(r['states'] for r in rows),'states',
          max(r['max_cpu_difference'] for r in rows),'max error',flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--solver',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['check','reference','grid','partial','verify'],required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--state',type=Path)
    a=p.parse_args()
    cards=list(map(int,a.devices.split(',')))
    assert len(set(cards))==len(cards)>0
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage in ('verify','partial'):
        return verify(a,plan(True)+plan(),a.stage=='verify')
    for pt in plan(True):
        loc=a.out/key(*pt);loc.mkdir(exist_ok=True,parents=True)
        if a.stage=='check':
            assert a.state and a.state.exists()
            write_params(str(loc/'params.json'),1.05,6,.8)
            for dev in cards:
                subprocess.run([sys.executable,str(HERE/'worker.py'),'--solver',str(a.solver),'--mode','check',
                                '--folder',str(loc),'--device',str(dev),'--field',pt[-1],'--state',str(a.state)],check=True)
            continue
        for dev in cards:
            check=json.loads((loc/('check%d.json'%dev)).read_text())
            assert len(check['tests'])==7
            assert max(max(x['errors'].values()) for x in check['tests'])<5e-9
    if a.stage=='check':return
    if a.stage=='grid':verify(a,plan(True),False);assert all((a.out/key(*pt)/'cpu_check.json').exists() for pt in plan(True))
    todo=queue.Queue();fail=[]
    points=plan(a.stage=='reference')
    (a.out/(a.stage+'_plan.json')).write_text(json.dumps(points)+'\n')
    for pt in points:todo.put(pt)
    def worker(dev):
        while True:
            try:pt=todo.get_nowait()
            except queue.Empty:return
            try:run(a,pt,dev)
            except Exception as exc:
                print('Failed',pt,repr(exc),flush=True)
                fail.append((pt,repr(exc)))
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(worker,cards))
    if fail:raise RuntimeError(fail)
    if a.stage=='reference':verify(a,points,False)
if __name__=='__main__':main()
