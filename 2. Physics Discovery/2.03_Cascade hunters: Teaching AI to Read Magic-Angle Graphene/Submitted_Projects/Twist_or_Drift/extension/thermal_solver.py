"""Finite two-temperature material grid, plus four independent control curves."""
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import argparse,sys,datetime,queue,json,os,time,subprocess
from cascade_hunters.params import write_params
import cascade_hunters as ch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'design'))
from sweep_extension import pack,clock

def design(stage):
    materials=sorted((round(r['theta']*100),round(r['eps']),round(r['w0w1']*10)) for r in ch.theory_index())
    assert len(set(materials))==86
    if stage=='reference':return [(105,6,8,T) for T in (6.,11.6,23.2,46.4)]
    if stage in ('pilot','resolution'):return [(t,6,8,T) for t in (104,106) for T in (6.,11.6)]
    assert stage=='paired'
    return [(t,e,r,T) for (t,e,r) in materials for T in (6.,11.6)]

def key(t,e,r,T):return 'th%03d_e%02d_r%d_T%03d'%(t,e,r,round(T*10))

def compute(a,point,dev):
    t,e,r,T=point; name=key(*point)
    folder=a.out/name;folder.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,IPT_NPROC='1',IPT_TERMS='lmf')
    refined=a.stage=='resolution'
    backend='cpu' if dev is None else 'cuda'
    tag=folder/'execution.json'
    if (folder/'finished.json').exists():
        d=json.loads((folder/'finished.json').read_text())
        record=json.loads(tag.read_text())
        assert (d['theta'],d['eps'],d['w0w1'],d['T'])==(t/100.,e,r/10.,T)
        assert record['backend']==backend and record['refined']==refined
        return
    print(clock(),name,dev,flush=True)
    params=folder/'params.json';write_params(str(params),t/100.,e,r/10.)
    states=folder/'states'
    if list(states.glob('nu_*.npz')):raise RuntimeError('Partial trajectory present under '+str(folder))
    if dev is not None:
        runner=HERE.parent/'gpu'/('run_refined.py' if refined else 'run_sweep.py')
        cmd=[sys.executable,'-u',str(runner),'--solver',str(a.solver),'--params',str(params),'--temperature',str(T),
             '--device',str(dev),'--directory',str(states)]
    else:
        env.update(IPT_PARAMS=str(params.resolve()),IPT_NPROC=str(a.threads))
        cmd=[sys.executable,'-u',str(a.solver/'src'/'sweep.py'),'--T',str(T),'--maxit','200','--dir',str(states),
             '--stop','4','--start','0','--step','0.1','--sample_len','6']
        if refined:cmd+=['--dw','0.125','--eta','0.25']
    started=clock()
    t0=time.perf_counter()
    with (folder/'progress.log').open('w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
    tag.write_text(json.dumps(dict(backend=backend,device=dev,started=started,seconds=time.perf_counter()-t0,
                           exit_code=p.returncode,refined=refined),indent=2)+'\n')
    p.check_returncode()
    pack(folder,t/100.,e,r/10.,T)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solver',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',choices=['reference','pilot','resolution','paired'],required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--subset',default='0/1')
    a=parser.parse_args()
    jobs=queue.Queue();fail=[]
    i,n=map(int,a.subset.split('/'))
    assert 0<=i<n
    plan=design(a.stage)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(a.stage+'_plan.json')).write_text(json.dumps(plan)+'\n')
    for p in plan[i::n]:jobs.put(p)
    cards=[None] if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    def worker(dev):
        while True:
            try:point=jobs.get_nowait()
            except queue.Empty:return
            try:compute(a,point,dev)
            except Exception as exc:
                fail.append((point,repr(exc)))
                print('error',point,repr(exc),flush=True)
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(worker,cards))
    if fail:raise RuntimeError(fail)
if __name__=='__main__':main()
