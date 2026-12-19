"""Fresh continuations without initialising from any coarse spectrum."""
from solve import (sys,ROOT,os,np,json,save,BASE,Path,PILOT,runpy,pack,argparse,
                   clock,ThreadPoolExecutor,subprocess,sha,time)
from restart import FINE,JUMPS,tag
def worker(a):
    t=a.folder.name
    n,dw,eta=FINE[t[0]]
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
        if kw.get('rng_seed') is None:kw['rng_seed']=BASE+round(nu*10)
        print('stream',f'{nu:+.2f}',kw['rng_seed'],flush=True)
        return original(nu,*x,**kw)
    dmft_ipt.solve=controlled
    down=a.seed is not None
    sys.argv=[str(root/'sweep.py'),'--start',str(a.start/10.),'--stop','0' if down else '4',
              '--step','-0.1' if down else '0.1','--T','11.6','--sample_len',str(n),'--dw',str(dw),
              '--eta',str(eta),'--maxit','200','--dir',str((a.folder/'states').resolve())]
    if down:sys.argv+=['--seed',str(a.seed.resolve())]
    runpy.run_path(sys.argv[0],run_name='__main__')

def run(a,c,d,gpu,seed=None):
    from cascade_hunters.params import write_params
    directory=a.out/(c+'_'+d)
    if (directory/'finished.json').exists():return json.loads((directory/'finished.json').read_text())
    directory.mkdir(exist_ok=True,parents=True)
    assert not (directory/'states').exists(),directory
    write_params(str(directory/'params.json'),1.05,6,.8)
    start=0 if seed is None else round(float(seed.stem[3:])*10)
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--solver',str(a.solver),
         '--out',str(a.out),'--folder',str(directory),'--gpu',str(gpu),'--start',str(start)]
    if seed is not None:cmd+=['--seed',str(seed)]
    wall=clock();now=time.monotonic()
    with (directory/'progress.log').open('w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
    save(directory/'execution.json',dict(utc=wall,device=gpu,first=start,stream=BASE,
              seconds=time.monotonic()-now,seed_sha256=sha(seed) if seed is not None else None,exit_code=p.returncode))
    p.check_returncode()
    return pack(directory,PILOT,d,start,BASE)
def main(a):
    ids=list(map(int,a.devices.split(',')))
    jobs=iter(['Q','R','P','S'])
    def card(gpu):
        for c in jobs:
            q=run(a,c,'U',gpu)
            src=a.out/(c+'_U')/'states'/('nu_%+.2f.npz'%(q['max_saved']/10.))
            run(a,c,'D',gpu,src)
    with ThreadPoolExecutor(len(ids)) as pool:list(pool.map(card,ids))
def compare(a):
    from comparison import read,common,projected
    from thermal_analysis import Library,tv,normalized
    w=Library(names=[]).w
    records={}
    strict=json.loads((a.compare/'summary.json').read_text())
    for c in FINE:
        t=[read(a.out/(c+'_'+d))[0] for d in ['U','D']]
        ix=common(t)
        if not ix:
            records[c]=dict(matched=[],gaps=[],anchors={},passed=False);continue
        z=projected(t,ix,w)
        gap=tv(z[0],z[1])
        ctrl={}
        for x in JUMPS:
            if x not in ix:continue
            u={}
            k=ix.index(x)
            for d in ('U','D'):
                i=tag(c,x,d)
                if not strict['records'][i].get('recheck',False):continue
                with np.load(a.compare/(i+'.npz'),allow_pickle=False) as f:
                    q=normalized(np.interp(w,f['w'],-f['Gloc'].imag.sum(1)/np.pi),w)
                    u['to_'+d]=[float(tv(q,z[n,k])) for n in range(2)]
            ok=bool('to_U' in u and 'to_D' in u and gap[k]>.05 and u['to_U'][0]<.05 and u['to_D'][1]<.05)
            ctrl[str(x)]=dict(gap=float(gap[k]),matched=ok,**u)
        records[c]=dict(matched=ix,gaps=gap.tolist(),anchors=ctrl,passed=ctrl.get('28',{}).get('matched',False))
        print(c,len(ix),ctrl.get('28'),flush=True)
    save(a.out/'summary.json',dict(records=records,success=all(records[k]['passed'] for k in ('P','Q'))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--folder',type=Path)
    p.add_argument('--gpu',type=int)
    p.add_argument('--start',type=int)
    p.add_argument('--seed',type=Path)
    p.add_argument('--compare',type=Path)
    a=p.parse_args()
    (worker if a.folder else compare if a.compare else main)(a)
