"""Fresh thermal controls for the same two orbital fields at the reference point."""
from grid import (Path,subprocess,sys,clock,HERE,pack,argparse,json,ThreadPoolExecutor,queue,
                  write_params,plan,key)
import time

def series(a):
    jobs=queue.Queue()
    cards=list(map(int,a.devices.split(',')))
    for t in (464,60,232):
        for p in plan(True):
            jobs.put((t,p))
    def worker(dev):
        while True:
            try:t,p=jobs.get_nowait()
            except queue.Empty:return
            f=p[-1];tag=key(*p)
            ref=a.original/tag
            check=json.loads((ref/('check%d.json'%dev)).read_text())
            assert len(check['tests'])==7 and max(max(x['errors'].values()) for x in check['tests'])<5e-9
            assert json.loads((ref/'cpu_check.json').read_text())['max_cpu_difference']<5e-9
            loc=a.out/(tag+'_T%03d'%t);loc.mkdir(exist_ok=True,parents=True)
            fixed=[sys.executable,'-u',str(HERE/'worker.py'),'--solver',str(a.solver),
                   '--field',f,'--folder',str(loc),'--device',str(dev),'--temperature',str(t/10.)]
            if not (loc/'finished.json').exists():
                assert not list((loc/'states').glob('nu_*.npz'))
                params=write_params(str(loc/'params.json'),1.05,6.,.8)
                assert params['thf']==json.loads((ref/'params.json').read_text())['thf']
                print(clock(),str(loc),dev,flush=True)
                start=time.monotonic()
                with (loc/'progress.log').open('w') as stream:
                    subprocess.run(fixed+['--mode','sweep'],stdout=stream,stderr=subprocess.STDOUT,check=True)
                (loc/'execution.json').write_text(json.dumps(dict(backend='cuda',field=f,device=dev,
                     seconds=time.monotonic()-start,exit_code=0))+'\n')
                pack(loc,1.05,6.,.8,t/10.)
            if not (loc/'cpu_check.json').exists():
                subprocess.run(fixed+['--mode','verify','--threads','1'],check=True)
            assert json.loads((loc/'finished.json').read_text())['T']==t/10.
            assert json.loads((loc/'cpu_check.json').read_text())['max_cpu_difference']<5e-9
            assert json.loads((loc/'projection.json').read_text())['max_projection_error']<1e-10
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(worker,cards))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    series(p.parse_args())
