"""Stop a new cold sweep as soon as the unchanged eligibility rule is impossible."""
from cold import ROOT,Path,sys,ThreadPoolExecutor,design,argparse,json
from thermal_solver import clock,write_params,key
import numpy as np,subprocess,csv,os,runpy
PILOT={(t,6,8) for t in (100,104,106,110)}
def admissible(valid):
    ids=np.flatnonzero(valid)
    return bool(len(ids)>=34 and ids[0]==0 and ids[-1]>=35 and max(np.diff(ids)[ids[:-1]<35])<=3)
def possible(prefix):return admissible([*prefix,*([True]*(41-len(prefix)))])
def store(f,d):
    tmp=f.with_suffix('.partial')
    tmp.write_text(json.dumps(d,sort_keys=True,allow_nan=False,indent=2)+'\n')
    tmp.replace(f)
def validate(args):
    groups=0;good=0;short=0
    for f in args.verify.glob('*/convergence.csv'):
        with f.open() as t:rows=list(csv.DictReader(t))
        ok=[r['converged']=='True' and abs(float(r['solver_nu'])-float(r['nu']))<.0002 for r in rows]
        assert len(ok)==41
        result=admissible(ok)
        for i in range(1,len(ok)+1):
            if not possible(ok[:i]):
                assert not result
                short+=int(i<41)
                break
        good+=int(result);groups+=1
    assert groups>0
    info=dict(paths=groups,eligible=good,preterminal_exclusions=short)
    print(info)
    store(args.out/'check.json',info)
class Closed(Exception):pass
def run(a):
    t,e,r=map(int,a.point.split(','))
    folder=a.out/key(t,e,r,.33)
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'finished.json').exists() or (folder/'no_convergence.json').exists():return
    assert not (folder/'states').exists(),folder
    path=folder/'params.json'
    write_params(str(path),t/100.,e,r/10.)
    os.environ.update(IPT_TERMS='lmf',IPT_PARAMS=str(path.resolve()),IPT_NPROC='1')
    for v in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(v,None)
    root=a.solver.resolve()/'src'
    sys.path[:0]=[str(root),str(ROOT/'gpu')]
    import cupy as cp
    cp.cuda.Device(a.device).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    import lmf_gpu
    lmf_gpu.enable()
    original=np.savez
    results=[];ok=[]
    def record(target,*pos,**f):
        original(target,*pos,**f)
        if Path(target).parent.resolve()!=(folder/'states').resolve():return
        n=round(float(Path(target).stem[3:])*10)
        assert n==len(results)
        passed=bool(f['converged'])
        record=dict(nu=n/10,converged=passed,chosen_attempt=int(f['attempt']),solver_nu=float(f['nu']),
                    mu_meV=float(f['mu']),nf=float(f['nf']),final_dsig=float(f['hist'][-1][7]),
                    it=int(f['hist'][-1][0]),attempted=True)
        results.append(record);ok.append(passed and abs(record['solver_nu']-n/10)<.0002)
        print('tick',n,ok[-1],flush=True)
        if n<40 and not possible(ok):raise Closed
    np.savez=record
    sys.argv=[str(root/'sweep.py'),'--start','0','--stop','4','--step','0.1','--T','0.33','--sample_len','6',
              '--maxit','200','--dir',str((folder/'states').resolve())]
    cause='complete'
    try:runpy.run_path(sys.argv[0],run_name='__main__')
    except Closed:cause='certificate'
    finally:np.savez=original
    n=len(results)
    if n<41 and cause=='complete':cause='solver_terminal'
    if cause=='certificate':assert not possible(ok) and possible(ok[:-1])
    later=list(range(n+int(cause=='solver_terminal'),41))
    for k in range(n,41):
        results.append(dict(nu=k/10.,converged=False,attempted=k not in later))
    with (folder/'convergence.csv').open('w',newline='') as dst:
        wr=csv.DictWriter(dst,fieldnames='nu converged chosen_attempt solver_nu mu_meV nf final_dsig it attempted'.split())
        wr.writeheader();wr.writerows(results)
    count=sum(x['converged'] for x in results)
    info=dict(theta=t/100.,eps=e,w0w1=r/10.,T=.33,retained=count,finished=clock(),
             excluded=[x['nu'] for x in results if not x['converged'] and x['attempted']],
             reason=cause,observed=n,prefix=ok,not_attempted=[s/10 for s in later],eligible=admissible(ok+[False]*(41-n)))
    store(folder/('finished.json' if count else 'no_convergence.json'),info)
def launch(a):
    ids=list(map(int,a.devices.split(',')))
    points=[p[:3] for p in design('paired') if p[-1]==6. and tuple(p[:3]) not in PILOT]
    assert len(set(points))==82
    jobs=iter(points)
    def card(d):
        for v in jobs:
            f=a.out/key(*v,.33)
            f.mkdir(exist_ok=True,parents=True)
            if (f/'finished.json').is_file() or (f/'no_convergence.json').is_file():continue
            print(clock(),f,d,flush=True)
            with (f/'progress.log').open('w') as log:
                subprocess.run([sys.executable,'-u',*sys.argv,'--point',','.join(map(str,v)),'--device',str(d)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print(clock(),f,'saved',flush=True)
    with ThreadPoolExecutor(len(ids)) as pool:list(pool.map(card,ids))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--verify',type=Path)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--point')
    p.add_argument('--device',type=int)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    (validate if a.verify else run if a.point else launch)(a)
