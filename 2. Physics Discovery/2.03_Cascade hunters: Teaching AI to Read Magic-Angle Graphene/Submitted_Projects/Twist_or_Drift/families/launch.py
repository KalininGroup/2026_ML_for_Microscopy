"""Rotate four arms over four devices, one finite static queue per process."""
from common import *
import subprocess, concurrent.futures,argparse


def tasks():
    conditions=[(f,k) for f in (0,3) for k in ACTUAL]
    out=[]
    for i in range(15):
        for j,seed in enumerate(SEEDS):
            r=(i+j)%4
            out.extend((i,f,k,seed) for f,k in conditions[r:]+conditions[:r])
    assert len(set(out))==240
    return out


def worker(a,device,jobs):
    cmd=[sys.executable,'-u',str(HERE/'fit.py'),'--root',str(a.root),'--out',str(a.out),
               '--device',device,'--jobs',json.dumps(jobs),'--epochs',str(2 if a.pilot else 36)]
    log=a.out/('device'+device+'.log')
    with log.open('a') as s:subprocess.run(cmd,stdout=s,stderr=subprocess.STDOUT,check=True)
    print('completed device',device,len(jobs),flush=True)


def main():
    p=argparse.ArgumentParser()
    for k in ('root','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    devices=a.devices.split(',')
    jobs=tasks()
    if a.pilot:jobs=jobs[:4]+jobs[16:20]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        parts=[pool.submit(worker,a,d,jobs[i::len(devices)]) for i,d in enumerate(devices)]
        for fut in parts:fut.result()
    assert len(list(a.out.glob('fold*/*.json')))==len(jobs)
    print('verified',len(jobs),'training runs')


if __name__=='__main__':main()
