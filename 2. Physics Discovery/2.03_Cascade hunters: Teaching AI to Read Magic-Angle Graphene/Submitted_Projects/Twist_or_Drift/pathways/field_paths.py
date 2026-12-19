"""Matched up and down sweeps for the orbital field sensitivity study."""
from solve import (sys,ROOT,Path,argparse,subprocess,runpy,os,time,json,ThreadPoolExecutor,sha,save,pack,
                   BASE,PILOT,label,clock)
sys.path.insert(0,str(ROOT/'interaction'))
FIELDS={'LMF':'lmf','HF':'','HF2':'u2'}
TEMPS=(464,116)
def runfolder(a,scheme,t,d):
    if (scheme,t)==('LMF',116):
        return a.bidir/label(PILOT,BASE,d)
    return a.out/f'{scheme}_{t}_{d}'

def worker(a):
    p=a.folder
    os.environ.update(IPT_TERMS=FIELDS[a.field],IPT_PARAMS=str((p/'params.json').resolve()),IPT_NPROC='1',IPT_BACKEND='numba')
    for key in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(key,None)
    root=a.solver.resolve()/'src'
    sys.path.insert(0,str(root))
    if a.verify:
        from verify_field import verify
        return verify(p,a.solver,1)
    import cupy as cp
    cp.cuda.Device(a.gpu).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    if a.field=='LMF':
        import lmf_gpu
        lmf_gpu.enable()
    else:
        import projected
        projected.enable()
    import dmft_ipt
    original=dmft_ipt.solve
    def controlled(nu,*x,**kw):
        if kw.get('rng_seed') is None:kw['rng_seed']=BASE+round(nu*10)
        print('stream',f'{nu:+.2f}',kw['rng_seed'],flush=True)
        return original(nu,*x,**kw)
    dmft_ipt.solve=controlled
    down=a.seed is not None
    sys.argv=[str(root/'sweep.py'),'--start',str(a.start/10.),'--stop','0' if down else '4',
              '--step','-0.1' if down else '0.1','--T',str(a.tick/10.),'--sample_len','6',
              '--maxit','200','--dir',str((p/'states').resolve())]
    if down:sys.argv.extend(['--seed',str(a.seed.resolve())])
    runpy.run_path(sys.argv[0],run_name='__main__')
    if a.field!='LMF':
        save(p/'projection.json',dict(field=a.field,max_projection_error=projected.Orbital.max_deviation))

def invoke(a,p,scheme,t,gpu=0,start=0,seed=None,verify=False):
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--solver',str(a.solver),
         '--folder',str(p),'--gpu',str(gpu),'--start',str(start),'--tick',str(t),'--field',scheme]
    if seed is not None:cmd+=['--seed',str(seed)]
    if verify:
        subprocess.run(cmd+['--verify'],check=True)
        return
    wall=clock();now=time.monotonic()
    with (p/'progress.log').open('w') as f:
        code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    save(p/'execution.json',dict(utc=wall,device=gpu,scheme=scheme,T=t/10.,first=start,stream=BASE,
         seconds=time.monotonic()-now,seed_sha256=sha(seed) if seed is not None else None,exit_code=code.returncode))
    code.check_returncode()

def run(a,scheme,t,device):
    from cascade_hunters.params import write_params
    seed=None
    for d in ('U','D'):
        p=runfolder(a,scheme,t,d)
        if not (p/'finished.json').exists():
            assert not (p/'states').exists(),f'Preserve and move the interrupted path {p} before a new solve'
            assert (scheme,t)!=('LMF',116),'Run the matched pilot first'
            p.mkdir(exist_ok=True,parents=True)
            write_params(str(p/'params.json'),1.05,6,.8)
            start=0 if seed is None else round(float(seed.stem[3:])*10)
            invoke(a,p,scheme,t,device,start,seed)
            pack(p,PILOT,d,start,BASE,t/10.)
        r=json.loads((p/'finished.json').read_text())
        assert r['T']==t/10. and r['stream']==BASE and r['direction']==d
        seed=p/'states'/('nu_%+.2f.npz'%(r['max_saved']/10.))
        assert seed.is_file()

def main(a):
    ids=list(map(int,a.devices.split(',')))
    jobs=[(s,t) for t in TEMPS for s in FIELDS]
    if not a.verify:
        todo=iter(jobs)
        def card(dev):
            for s,t in todo:run(a,s,t,dev)
        with ThreadPoolExecutor(len(ids)) as pool:list(pool.map(card,ids))
    else:
        checks={}
        for s,t in jobs:
            for d in 'UD':
                p=runfolder(a,s,t,d)
                path=p/'cpu_check.json'
                if not path.is_file():invoke(a,p,s,t,verify=True)
                check=json.loads(path.read_text())
                meta=json.loads((p/'finished.json').read_text())
                assert check['states']==meta['retained'] and check['max_cpu_difference']<5e-9
                checks[f'{s}_{t}_{d}']={k:x for k,x in check.items() if k!='rows'}
        assert len(checks)==12
        save(a.out/'verification.json',checks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('field_paths'))
    p.add_argument('--bidir',type=Path,default=Path('bidir'))
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--folder',type=Path)
    p.add_argument('--gpu',type=int)
    p.add_argument('--start',type=int)
    p.add_argument('--tick',type=int,choices=TEMPS)
    p.add_argument('--field',choices=list(FIELDS))
    p.add_argument('--seed',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    (worker if a.folder else main)(a)
