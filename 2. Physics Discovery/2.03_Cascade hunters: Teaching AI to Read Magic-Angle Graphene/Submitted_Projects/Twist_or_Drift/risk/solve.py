"""Direct solutions between all preceding grid coordinates."""
import sys
from pathlib import Path
import numpy as np
import datetime,argparse,subprocess,os,time,json,queue
from concurrent.futures import ThreadPoolExecutor
from cascade_hunters.params import write_params,thf_params
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'design'))
from sweep_extension import pack

def design():
    points=[(t,e,r) for i in [0,1] for t in range(1005+i*10,1076,20)
            for e in range(425+i*50,976,100) for r in (725+i*50,825+i*50)]
    anchor=[points[i] for i in (0,47,48,95)]
    pts=anchor+[i for i in points if i not in anchor]
    assert len(set(pts))==len(pts)==96
    return pts

def folder(p):
    return 'th%04d_e%03d_r%03d'%p

def verify(point):
    t,e,r=point
    ref=thf_params(t/1000.,e/100.,r/1000.)['thf']
    a=t//20*20
    b=r//100*100
    nodes=[(thf_params(x/1000.,6.,y/1000.)['thf'],
              (1.-abs(x-t)/20.)*(1.-abs(y-r)/100.))
            for x in (a,a+20) for y in (b,b+100)]
    def val(k):
        factor=600./e if k in ('U','U2','W1','W3','J','KDH','V','WAV') else 1.
        return factor*sum(w*n[k] for n,w in nodes)
    d=max(abs(v-val(k)) for k,v in ref.items())
    assert d<1.e-9,d
    return float(d)

def run(a,pt,dev):
    t,e,r=pt
    theta=t/1000.;eps=e/100.;ratio=r/1000.
    loc=a.out/folder(pt);loc.mkdir(parents=True,exist_ok=True)
    if (loc/'finished.json').exists():
        m=json.loads((loc/'finished.json').read_text())
        assert (m['theta'],m['eps'],m['w0w1'])==(theta,eps,ratio)
        return
    params=loc/'params.json'
    write_params(str(params),theta,eps,ratio)
    states=loc/'states'
    if list(states.glob('nu_*.npz')):raise RuntimeError('Partial calculation '+str(loc))
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(),loc,dev,flush=True)
    env=dict(os.environ,IPT_TERMS='lmf',IPT_PARAMS=str(params.resolve()),IPT_NPROC='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    start=time.monotonic()
    cmd=[sys.executable,'-u',str(HERE/'gpu'/'run_sweep.py'),'--solver',str(a.solver),
         '--device',str(dev),'--params',str(params),'--directory',str(states)]
    with (loc/'progress.log').open('w') as dst:
        ret=subprocess.run(cmd,env=env,stdout=dst,stderr=subprocess.STDOUT)
    (loc/'execution.json').write_text(json.dumps(dict(backend='cuda',device=dev,seconds=time.monotonic()-start,
                      exit_code=ret.returncode))+'\n')
    ret.check_returncode()
    pack(loc,theta,eps,ratio,11.6)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--solver',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['anchor','rest','all','check'],required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    names=design()
    errors={folder(k):verify(k) for k in names}
    print('Hamiltonians',len(errors),'maximum error',max(errors.values()))
    (a.out/'design.json').write_text(json.dumps(dict(points=names,errors=errors),sort_keys=True,indent=2)+'\n')
    items=queue.Queue()
    for item in {'anchor':names[:4],'rest':names[4:],'all':names,'check':[]}[a.stage]:items.put(item)
    devices=list(map(int,a.devices.split(',')))
    assert len(devices)==len(set(devices)) and len(devices)>0
    def worker(dev):
        while True:
            try:pt=items.get_nowait()
            except queue.Empty:return
            run(a,pt,dev)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker,devices))
if __name__=='__main__':main()
