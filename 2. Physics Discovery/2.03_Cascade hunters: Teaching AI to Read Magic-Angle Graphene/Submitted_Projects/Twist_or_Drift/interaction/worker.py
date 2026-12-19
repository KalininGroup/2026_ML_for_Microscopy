"""One sweep, parity check, or independent upstream reevaluation."""
from pathlib import Path
import sys,os,runpy,argparse,time,json
p=argparse.ArgumentParser()
p.add_argument('--solver',type=Path,required=True)
p.add_argument('--device',type=int,default=0)
p.add_argument('--folder',type=Path,required=True)
p.add_argument('--field',choices=['HF','HF2'],required=True)
p.add_argument('--mode',choices=['check','sweep','verify'],required=True)
p.add_argument('--state',type=Path)
p.add_argument('--threads',type=int,default=1)
p.add_argument('--temperature',type=float,default=11.6)
a=p.parse_args()
THF={'HF':'','HF2':'u2'}
os.environ.update(IPT_TERMS=THF[a.field],IPT_PARAMS=str((a.folder/'params.json').resolve()),
                  IPT_NPROC=str(a.threads),IPT_BACKEND='numba')
for var in ('IPT_U','IPT_U2','IPT_T0'):os.environ.pop(var,None)
sys.path.insert(0,str(a.solver.resolve()/'src'))
ROOT=Path(__file__).resolve().parents[1]
if a.mode=='verify':
    from verify_field import verify
    verify(a.folder,a.solver,a.threads)
else:
    import cupy as cp
    cp.cuda.Device(a.device).use()
    cp.get_default_memory_pool().set_limit(size=768*2**20)
    import projected
    if a.mode=='check':
        # The same suite as LMF, with the orbital-dependent solver substituted.
        sys.argv=['check_lmf.py','--solver',str(a.solver),'--device',str(a.device),'--out',
                  str(a.folder/('check%d.json'%a.device)),'--iterations','3']
        if a.state:sys.argv.extend(['--state',str(a.state)])
        import check_lmf
        check_lmf.gpu=type('OrbitalModule',(),{'FastLattice':projected.Orbital})
        check_lmf.run()
        import numpy as np
        for s in (1.+0j,1j):
            H=np.eye(12,dtype=complex);H[1,2]=s;H[2,1]=s.conjugate()
            try:projected.static(H)
            except ValueError:pass
            else:raise AssertionError('Accepted forbidden term')
    else:
        projected.enable()
        start=time.perf_counter()
        sys.argv=[str(a.solver.resolve()/'src'/'sweep.py'),'--start','0','--stop','4','--step','0.1',
                  '--T',str(a.temperature),'--sample_len','6','--maxit','200','--dir',str(a.folder.resolve()/'states')]
        runpy.run_path(sys.argv[0],run_name='__main__')
        info=dict(field=a.field,max_projection_error=projected.Orbital.max_deviation,seconds=time.perf_counter()-start)
        print(info,flush=True)
        (a.folder/'projection.json').write_text(json.dumps(info)+'\n')
