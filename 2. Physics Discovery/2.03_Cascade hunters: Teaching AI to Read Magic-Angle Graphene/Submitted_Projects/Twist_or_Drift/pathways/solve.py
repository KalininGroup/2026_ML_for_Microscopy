"""Numerical continuation in both directions with paired random streams."""
import os,sys,runpy,csv,json,argparse,subprocess,hashlib,time,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/t) for t in ('gpu','extension','design')]
from thermal_solver import design,clock
BASE=202612170
CONTROL=202612670
PILOT=(105,6,8)
def keys():
    return [point[:3] for point in design('paired') if point[-1]==11.6]
def label(q,seed,d):
    t,e,r=q
    return 'th%03d_e%02d_r%d_'%(t,e,r)+('A' if seed==BASE else 'B')+d
def seq(a):
    if a.stage=='pilot':return [(PILOT,BASE)]
    if a.stage=='control':return [((t,6,8),CONTROL) for t in (105,100,102,104,106,108,110)]
    assert a.stage=='grid'
    return [(v,BASE) for v in keys()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(p,d):
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def worker(a):
    os.environ.update(IPT_TERMS='lmf',IPT_PARAMS=str((a.folder/'params.json').resolve()),IPT_NPROC='1')
    for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
    root=a.solver.resolve()/'src'
    sys.path.insert(0,str(root))
    import cupy as cp
    cp.cuda.Device(a.gpu).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    import lmf_gpu
    lmf_gpu.enable()
    import dmft_ipt
    original=dmft_ipt.solve
    def controlled(nu,*x,**kw):
        if kw.get('rng_seed') is None:
            kw['rng_seed']=a.stream+round(nu*10)
        print('stream',f'{nu:+.2f}',kw['rng_seed'],flush=True)
        return original(nu,*x,**kw)
    dmft_ipt.solve=controlled
    down=a.seed is not None
    sys.argv=[str(root/'sweep.py'),'--start',str(a.start/10.),'--stop','0' if down else '4',
              '--step','-0.1' if down else '0.1','--T','11.6','--sample_len','6',
              '--maxit','200','--dir',str((a.folder/'states').resolve())]
    if down:sys.argv.extend(['--seed',str(a.seed.resolve())])
    runpy.run_path(sys.argv[0],run_name='__main__')

def pack(directory,material,direction,start,stream,temperature=11.6):
    t,e,r=material
    folder=directory/'states'
    if (folder/'nu_-0.00.npz').exists():
        assert not (folder/'nu_+0.00.npz').exists()
        (folder/'nu_-0.00.npz').rename(folder/'nu_+0.00.npz')
    actual={round(10*float(f.stem[3:])):f for f in folder.glob('nu_*.npz')}
    path=list(range(41)) if direction=='U' else list(range(start,-1,-1))
    lines=(directory/'progress.log').read_text().splitlines()
    assert set(path[:len(actual)])==set(actual)
    # A descending initialization may fail on all three attempts at the very first point.
    # Require the explicit terminal event below, and retain it as an empty result.
    if not actual:assert direction=='D' and (directory/'execution.json').is_file()
    lost=None
    if len(actual)<len(path):
        lost=path[len(actual)]/10.
        assert any('all attempts failed' in s and abs(float(s.split(':')[0].split()[1])-lost)<1.e-6 for s in lines)
    data=[];spec=[];w=None
    seen=[l.split() for l in lines if l.startswith('stream ')]
    first=[round(float(i[1])*10) for i in seen if int(i[2])>=stream]
    assert first==path[:len(actual)+int(lost is not None)]
    assert all(int(i[2]) in (stream+round(10*float(i[1])),1001,1002) for i in seen)
    for n in range(41):
        q=dict(nu=n/10.,converged=False,attempted=n in actual or (n/10.==lost))
        if n in actual:
            with np.load(actual[n],allow_pickle=False) as f:
                q.update(converged=bool(f['converged']),chosen_attempt=int(f['attempt']),
                         solver_nu=float(f['nu']),mu_meV=float(f['mu']),nf=float(f['nf']),
                         final_dsig=float(f['hist'][-1][7]),it=int(f['hist'][-1][0]))
                if q['converged']:
                    if w is None:w=f['w']
                    assert np.array_equal(w,f['w']) and np.isclose(f['T'],temperature)
                    G=f['Gloc']
                    spec.append((n/10.,-G[:,8:].imag.sum(1)/np.pi,-G[:,:8].imag.sum(1)/np.pi))
        data.append(q)
    with (directory/'convergence.csv').open('w',newline='') as dst:
        wr=csv.DictWriter(dst,fieldnames='nu converged chosen_attempt solver_nu mu_meV nf final_dsig it attempted'.split())
        wr.writeheader();wr.writerows(data)
    if spec:
        nu,Af,Ac=map(np.asarray,zip(*spec))
        assert np.isfinite(Af).all() and np.isfinite(Ac).all()
        np.savez_compressed(directory/'spectrum.npz',nu=nu,w=w,Af=Af,Ac=Ac)
    meta=dict(theta=t/100.,eps=e,w0w1=r/10.,T=temperature,retained=len(spec),excluded=[v['nu'] for v in data if not v['converged']],
              finished=clock(),failed_without_state=lost,start=start/10.,direction=direction,stream=stream,
              attempts=len(seen),max_saved=max(actual,default=None),min_saved=min(actual,default=None))
    save(directory/('finished.json' if spec else 'no_convergence.json'),meta)
    print(directory.name,len(spec),meta['excluded'],flush=True)
    return meta

def run(a,material,stream,direction,device,seed=None):
    from cascade_hunters.params import write_params
    directory=a.out/label(material,stream,direction)
    for k in ('finished.json','no_convergence.json'):
        if (directory/k).exists():return json.loads((directory/k).read_text())
    directory.mkdir(exist_ok=True,parents=True)
    assert not (directory/'states').exists(),f'Preserve and move the interrupted directory {directory} before a new solve'
    t,e,r=material
    write_params(str(directory/'params.json'),t/100.,e,r/10.)
    start=0 if seed is None else round(float(seed.stem[3:])*10)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--solver',str(a.solver),
         '--out',str(a.out),'--folder',str(directory),'--gpu',str(device),'--start',str(start),'--stream',str(stream)]
    if seed is not None:cmd+=['--seed',str(seed)]
    wall=clock();now=time.monotonic()
    with (directory/'progress.log').open('w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    save(directory/'execution.json',dict(utc=wall,device=device,first=start,stream=stream,
              seconds=time.monotonic()-now,seed_sha256=sha(seed) if seed is not None else None,exit_code=p.returncode))
    p.check_returncode()
    return pack(directory,material,direction,start,stream)
def main(a):
    ids=list(map(int,a.devices.split(',')))
    jobs=iter(seq(a))
    def card(dev):
        for v,s in jobs:
            q=run(a,v,s,'U',dev)
            src=a.out/label(v,s,'U')/'states'/('nu_%+.2f.npz'%(q['max_saved']/10.))
            assert src.is_file()
            run(a,v,s,'D',dev,src)
    with ThreadPoolExecutor(len(ids)) as pool:list(pool.map(card,ids))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['pilot','grid','control'])
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--folder',type=Path)
    p.add_argument('--gpu',type=int)
    p.add_argument('--start',type=int)
    p.add_argument('--stream',type=int)
    p.add_argument('--seed',type=Path)
    a=p.parse_args()
    (worker if a.folder else main)(a)
