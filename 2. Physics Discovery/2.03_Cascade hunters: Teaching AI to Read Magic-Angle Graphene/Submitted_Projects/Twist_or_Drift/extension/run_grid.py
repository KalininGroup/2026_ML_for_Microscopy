"""Compute a predefined finite symmetric expansion of the challenge library."""
import argparse,sys,json,subprocess,datetime,queue,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from extended_parameters import write_params
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'design'))
from sweep_extension import pack

def design(stage):
    anchor=[(t,6,8) for t in (112,98,114,96)]
    rest=[(t,e,r) for e in [4,8,6,10,5,7,9] for r in [8,9,7] for t in [112,98,114,96]
          if (e%2==0 or r==8) and (t,e,r) not in anchor]
    assert len(set(anchor+rest))==60
    return {'anchor':anchor,'rest':rest,'all':anchor+rest}[stage]

def compute(a,typ,pt,dev):
    t,e,r=pt
    theta=t/100.;ratio=r/10
    target=a.out/('th%03d_e%02d_r%d'%(t,e,r))
    target.mkdir(exist_ok=True,parents=True)
    if (target/'finished.json').exists():
        info=json.loads((target/'finished.json').read_text())
        assert (info['theta'],info['eps'],info['w0w1'])==(theta,e,ratio)
        assert json.loads((target/'execution.json').read_text())['backend']==typ
        return
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(),target,typ,dev,flush=True)
    params=target/'params.json';write_params(str(params),theta,e,ratio)
    states=target/'states'
    if list(states.glob('nu_*.npz')):raise RuntimeError('Partial trajectory present under '+str(target))
    env=dict(os.environ,IPT_TERMS='lmf',IPT_PARAMS=str(params.resolve()),IPT_NPROC=str(a.threads),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if typ=='cpu':
        cmd=[sys.executable,'-u',str(a.solver/'src'/'sweep.py'),'--start','0','--stop','4','--step','0.1','--T','11.6',
             '--sample_len','6','--maxit','200','--dir',str(states)]
    else:
        cmd=[sys.executable,'-u',str(HERE.parent/'gpu'/'run_sweep.py'),'--solver',str(a.solver),
             '--device',str(dev),'--params',str(params),'--directory',str(states)]
    started=datetime.datetime.now(datetime.timezone.utc).isoformat()
    start=time.perf_counter()
    with (target/'progress.log').open('w') as dst:
        ret=subprocess.run(cmd,env=env,stdout=dst,stderr=subprocess.STDOUT)
    (target/'execution.json').write_text(json.dumps(dict(backend=typ,device=dev,started=started,
                         seconds=time.perf_counter()-start,exit_code=ret.returncode),indent=2)+'\n')
    ret.check_returncode()
    pack(target,theta,e,ratio,11.6)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--solver',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',choices=['anchor','rest','all'],default='anchor')
    parser.add_argument('--devices',default='0,1,2,3',help='Comma-separated GPU IDs, or cpu')
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--subset',default='0/1',help='Shard index/number, zero based')
    a=parser.parse_args()
    i,n=map(int,a.subset.split('/'))
    assert 0<=i<n
    jobs=queue.Queue()
    for pt in design(a.stage)[i::n]:jobs.put(pt)
    typ='cpu' if a.devices=='cpu' else 'cuda'
    devices=[None] if typ=='cpu' else [int(k) for k in a.devices.split(',')]
    assert len(devices)==len(set(devices)) and len(devices)>0
    failed=[]
    def worker(dev):
        while True:
            try:pt=jobs.get_nowait()
            except queue.Empty:return
            try:compute(a,typ,pt,dev)
            except Exception as err:
                failed.append((pt,str(err)));print('error',pt,err,flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        future=[pool.submit(worker,d) for d in devices]
        for f in future:f.result()
    if failed:raise RuntimeError(failed)
if __name__=='__main__':main()
